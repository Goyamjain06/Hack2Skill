"""Explainer agent: plain language for a first-time investor, in English or Hindi.

Rule-based templates always work; with Gemini configured, the model rewrites
the *verified* facts in simpler words. Its text is fact-checked: if it contains
a figure that is not in the facts it was given, the template is used instead.
Either way the result passes through the compliance guardrails.
"""

from __future__ import annotations

import re

from research_desk.agents import guardrails
from research_desk.agents.llm import LLMClient
from research_desk.models import Forecast, Portfolio


def _pct(p: float) -> str:
    return f"{round(p * 100)}%"


def _confidence_hi(p: float) -> str:
    edge = abs(p - 0.5)
    if edge < 0.05:
        return "कम (लगभग सिक्का उछालने जैसा)"
    if edge < 0.10:
        return "मध्यम"
    return "थोड़ा ज़्यादा (फिर भी अनिश्चित)"


def template_en(fc: Forecast) -> str:
    """Plain-English explanation built only from the forecast's own verified facts."""
    bulls = [c for c in fc.verified_claims if c.stance == "bull"][:2]
    bears = [c for c in fc.verified_claims if c.stance == "bear"][:2]
    lines = [
        f"**In one line:** our desk thinks there is a {_pct(fc.p_outperform)} chance that {fc.name} does better than the "
        f"{fc.benchmark} (a basket of India's 50 biggest companies) over the next 4 weeks.",
        f"**How sure are we?** {fc.confidence_label}. 50% would mean we have no idea; we never go beyond 70% because "
        "short-term prices are very hard to predict.",
    ]
    if bulls:
        lines.append("**Reasons it could do better:** " + " ".join(c.text for c in bulls))
    if bears:
        lines.append("**Reasons it could do worse:** " + " ".join(c.text for c in bears))
    if fc.held_out_docs:
        lines.append(
            f"**What we ignored:** {len(fc.held_out_docs)} rumour(s), unverified post(s) or suspicious document(s). "
            "We do not act on claims we cannot check."
        )
    if fc.invalidation:
        lines.append("**What would change our mind:** " + fc.invalidation[0])
    return "\n\n".join(lines)


def template_hi(fc: Forecast) -> str:
    """Plain-Hindi explanation built only from the forecast's own verified facts."""
    bull_n = sum(1 for c in fc.verified_claims if c.stance == "bull")
    bear_n = sum(1 for c in fc.verified_claims if c.stance == "bear")
    lines = [
        f"**एक लाइन में:** हमारे अनुमान के अनुसार अगले 4 हफ़्तों में {fc.name} के {fc.benchmark} "
        f"(भारत की 50 सबसे बड़ी कंपनियों का समूह) से बेहतर प्रदर्शन करने की संभावना {_pct(fc.p_outperform)} है।",
        f"**हम कितने पक्के हैं?** {_confidence_hi(fc.p_outperform)}। 50% का मतलब है कि कुछ पता नहीं; "
        "हम कभी 70% से ज़्यादा भरोसा नहीं दिखाते क्योंकि कम समय में शेयर का भाव बताना बहुत मुश्किल है।",
        f"**सबूत:** पक्ष में {bull_n} जाँचे हुए तर्क, विपक्ष में {bear_n} जाँचे हुए तर्क। हर तर्क का स्रोत ऐप में दिखाया गया है।",
    ]
    if fc.held_out_docs:
        lines.append(
            f"**हमने क्या नज़रअंदाज़ किया:** {len(fc.held_out_docs)} अफ़वाह, बिना पुष्टि वाली पोस्ट या संदिग्ध दस्तावेज़। "
            "जिस बात की पुष्टि नहीं हो सकती, उस पर हम फ़ैसला नहीं करते।"
        )
    if fc.last_price:
        lines.append(f"**अभी का भाव:** INR {fc.last_price:,.2f}")
    return "\n\n".join(lines)


_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_NUMBER = re.compile(r"\d+(?:,\d{2,3})*(?:\.\d+)?")
#: Figures any explanation may use: the 50% coin flip, the 30–70% bounds, "NIFTY 50", "4 weeks", "20 trading days", "100".
_STANDARD_FIGURES = (50.0, 30.0, 70.0, 4.0, 20.0, 100.0)
#: Bare counts up to this size ("2 reasons") are not treated as factual figures.
_MAX_PLAIN_COUNT = 10


def unsupported_numbers(text: str, facts: str) -> list[str]:
    """Figures in ``text`` that match no figure in ``facts`` (after rounding); Devanagari digits included."""
    allowed = [float(m.replace(",", "")) for m in _NUMBER.findall(facts.translate(_DEVANAGARI_DIGITS))]
    allowed += _STANDARD_FIGURES
    plain = text.translate(_DEVANAGARI_DIGITS)
    out = []
    for match in _NUMBER.finditer(plain):
        value = float(match.group().replace(",", ""))
        is_percent = plain[match.end() : match.end() + 2].lstrip().startswith("%")
        if value <= _MAX_PLAIN_COUNT and value.is_integer() and not is_percent:
            continue
        if not any(abs(value - a) <= max(0.6, 0.02 * a) for a in map(abs, allowed)):
            out.append(match.group())
    return out


def explain(fc: Forecast, lang: str = "en", llm: LLMClient | None = None) -> tuple[str, list[str]]:
    """Explain a forecast for a first-time investor; returns ``(text, notes)``.

    ``notes`` lists guardrail rewrites and, if the model's text was rejected by
    the fact check, why the template was used instead.
    """
    template = template_hi(fc) if lang == "hi" else template_en(fc)
    text, notes = template, []
    if llm is not None and llm.enabled:
        facts = "\n".join(f"- {c.text}" for c in fc.verified_claims[:8])
        language = "simple Hindi (Devanagari script)" if lang == "hi" else "simple English"
        data = llm.generate_json(
            "Rewrite the desk's verified findings for a first-time investor. Use ONLY the facts given. "
            "No advice, no 'buy'/'sell' instructions, no promises. Max 150 words. "
            'Return JSON {"explanation": str} using short paragraphs.',
            f"Write in {language}.\nForecast: {fc.headline()} (confidence: {fc.confidence_label}).\n"
            f"Verified facts:\n<evidence>\n{facts}\n</evidence>\nItems ignored as unverified/hostile: {len(fc.held_out_docs)}.",
        )
        candidate = data.get("explanation") if isinstance(data, dict) else None
        if isinstance(candidate, str) and candidate.strip():
            invented = unsupported_numbers(candidate, f"{template}\n{fc.headline()}\n{facts}")
            if invented:
                notes.append(
                    f"fact check: AI text used figures not in the verified facts ({', '.join(invented[:3])}), so the template was used"
                )
            else:
                text = candidate.strip()
    text, rewrites = guardrails.enforce(text, lang)
    return text, notes + rewrites


def portfolio_explainer(pf: Portfolio, lang: str = "en") -> str:
    """Short plain-language summary of the paper portfolio and its limits."""
    n = len(pf.positions)
    cash_pct = pf.cash_inr / pf.capital_inr if pf.capital_inr else 1.0
    if lang == "hi":
        text = (
            f"यह एक काल्पनिक (पेपर) पोर्टफोलियो है: INR {pf.capital_inr:,.0f} में से {n} शेयर, "
            f"और {cash_pct:.0%} नकद सुरक्षा के लिए रखा गया है। कोई भी एक शेयर 15% से ज़्यादा नहीं, "
            "और एक सेक्टर 35% से ज़्यादा नहीं।"
        )
    else:
        text = (
            f"This is a pretend (paper) portfolio: INR {pf.capital_inr:,.0f} of virtual money spread over {n} stocks, "
            f"with {cash_pct:.0%} kept in cash as a cushion. No single stock is allowed above 15% and no sector above 35%, "
            "so one bad surprise cannot sink the whole portfolio."
        )
    return guardrails.enforce(text, lang)[0]
