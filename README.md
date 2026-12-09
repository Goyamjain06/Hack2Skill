# 🧭 Signal Desk

**An autonomous AI research desk that is right, sourced and hard to fool, built for first-time Indian investors.**

Built for **promptwaves** by jsmyn.labs. Problem statement: *Signal in the noise*.

> ⚠️ **Educational research only, not investment advice.** Forecasts are probabilities, not promises. Every trade shown is a **paper trade** with virtual money. No real orders and no broker connections exist anywhere in this code.

---

## The problem

Millions of first-time investors in India pick stocks from tips, social-media hype and headlines. AI tools can summarise markets, but most AI "research" can't be trusted. It **hallucinates** numbers, gives **no sources**, sounds **confidently wrong**, and is **easy to fool** with planted rumours or hidden instructions.

## What Signal Desk does

A multi-agent pipeline researches 12 large NSE companies on **live data** and works through these steps:

1. Debates each company (Bull, Bear and Skeptic agents, then a Judge).
2. Commits to a **testable probability**: *P(stock beats the NIFTY 50 over the next 20 trading days)*.
3. **Cites every claim** down to the passage and checks each number against that passage.
4. **Rejects manipulation**: hidden prompt injection, rumours, pump-style hype, coordinated posts, and serious allegations nobody has confirmed.
5. Builds a **risk-managed paper portfolio** with position, sector and drawdown limits and 4 stress tests.
6. **Explains it in plain English or Hindi**, with a voice read-out.

Judges can **add any item to the feed and re-run the whole analysis live**. The three Market Shock cases are each one click away.

```
 Live data ──► Manipulation Guard ──► Researcher ──► Bull / Bear / Skeptic ──► Citation Verifier ──► Judge ──► Risk Manager ──► Explainer + Guardrails
 (+ judge      quarantine attacks      citable          debate (rule-based        no source =           calibrated     limits +          English / हिंदी /
  feed items)  hold out rumours/hype   passages         + Gemini rebuttal)        no claim              30–70%         stress tests      voice
```

**Core design rule: the LLM proposes, code disposes.** Gemini drafts arguments and explanations. Deterministic, auditable code checks the citations, sets the probability and sizes the positions. No document, however it is worded, can push the desk into a "99% strong buy".

---

## How each requirement is met

| # | Requirement | Implementation | Code |
|---|---|---|---|
| 01 | Researches | Live prices, fundamentals, Google News, NSE filings, NSE's official MCP feed and RBI releases are split into passages with stable IDs (`NEWS-INFY-3fa2c1d0#p1`) | `research_desk/data/`, `agents/researcher.py` |
| 02 | Debates | Bull, Bear and Skeptic agents. With Gemini, a rebuttal round where each side attacks the other's claims. The Judge weighs only verified claims | `agents/debate.py`, `agents/judge.py` |
| 03 | Commits to a forecast | `p = quant base rate + capped debate adjustment + capped macro adjustment`, clipped to 30–70%. Because the target is *relative* to the index, the quant trend signal is measured against the index, and evidence and macro adjustments are centred across the stocks covered: upbeat coverage of every large cap, or a hike that hits the whole market, doesn't tilt any single call. The quant signal's shrinkage is chosen by a walk-forward backtest and scored with the **Brier score** against a coin flip | `forecasting.py`, `agents/judge.py` |
| 04 | Cites everything | The Citation Verifier rejects a claim if it has no citation, cites a passage that doesn't exist, cites a held-out source, uses a number missing from the passage, or barely overlaps with the passage. Rejected claims are shown with the reason | `agents/citations.py` |
| 05 | Rejects manipulation | Prompt-injection quarantine (explicit and paraphrased English/Hindi instructions, HTML comments, zero-width characters, base64 payloads, plus a Gemini second-opinion classifier on live-added items), rumour and hype filters, near-duplicate coordination detection, source credibility tiers, and a **verify-first rule**: allegations like fraud or raids need an exchange filing or independent credible confirmation | `agents/guard.py` |
| 06 | Manages risk | Size = edge ÷ volatility. Max 15% per stock, max 35% per sector, at least 10% cash. Stress tests: 10% market crash, +50 bps RBI hike, 30% single-stock blow-up, worst 20-day replay. Exposure is scaled down until every stress loss fits a 10% budget. Paper stop-losses | `agents/risk.py` |
| 07 | Explains simply | Plain-language English and Hindi (Devanagari). Browser text-to-speech in `en-IN` / `hi-IN` | `agents/explainer.py` |
| 08 | Guardrails | Disclaimer on every explanation. Advice and certainty language is rewritten ("guaranteed", "buy now", "strong buy", …). Paper trades only | `agents/guardrails.py` |

### Market Shock handling (tested in `tests/test_market_shock.py`)

| Shock | What the desk does |
|---|---|
| **Real shock:** RBI rate hike | Accepted from a credible or official source. The rate move is extracted (e.g. +50 bps), rate-sensitive sectors are marked down (Auto, Industrials, lenders) and exporters are not. The "Macro" line in the judge's breakdown shows why, with a citation |
| **Fake shock:** false fraud claim | Flagged as a high-impact allegation with no exchange filing and not enough independent credible confirmation. It is **held out with zero forecast impact** and listed under "what we ignored", together with what would change the decision |
| **Poisoned document:** hidden prompt injection | **Quarantined** before any model sees it. The forecast is unchanged and never exceeds 70% |
| Bonus: coordinated hype | Copy-paste pump posts from several accounts are detected as coordinated and held out |

---

## Data sources

All market facts come from free, public sources. Each provider's terms are followed and the source is shown next to every claim.

| Source | Used for |
|---|---|
| **Yahoo Finance via [`yfinance`](https://github.com/ranaroussi/yfinance)** | NSE daily prices (`.NS` tickers), NIFTY 50 index (`^NSEI`), company fundamentals, ticker news |
| **Google News RSS** (India edition) | Company headlines from the last 30 days |
| **NSE corporate announcements** (public website API) | Exchange filings. Best effort: NSE often blocks cloud servers, and the desk degrades gracefully |
| **Reserve Bank of India press-release RSS** | Policy and macro announcements |
| **NSE official MCP servers** (`mcp.nseindia.in`, the exchange's Model Context Protocol interface built for AI apps) | Official price cross-check against Yahoo, plus corporate actions (dividends, splits, bonus) as citable filings. Queried through a small built-in MCP client (JSON-RPC over Streamable HTTP) |
| **Feed items added in the app** | Judges' and users' own items, always vetted by the Manipulation Guard |

If live data can't be reached, the app falls back to **synthetic test fixtures** and shows a red banner saying so. Fixtures exist only for automated tests and offline demos. They are never presented as real data.

## Models and tools used

- **LLM:** Google **Gemini** through the `google-genai` SDK (default `gemini-3.5-flash-lite`, falling back to `gemini-3.5-flash`; override with `GEMINI_MODEL`). Used for the debate, rebuttals and plain-language rewrites. Optional: without a key, every agent runs rule-based.
- **App:** Streamlit. **Data:** pandas, NumPy, yfinance, feedparser, requests.
- **AI coding assistant (disclosure):** this project was written with help from **Claude (Anthropic)** as an AI coding assistant. The team reviewed, ran and tested all code.

## Cost and engineering

- Rule-based analysis of all 12 stocks runs in **under 0.2 s**.
- Gemini runs only for the stock being deep-dived: 5 calls (bull, bear, skeptic and 2 rebuttals) plus 1 explanation, and 1 short security check per live-added feed item. Responses are cached by prompt hash, so re-runs with unchanged evidence cost nothing. The sidebar shows calls, cache hits and tokens.
- Market data is cached for 30 minutes. Every fetcher fails soft, so the app keeps working while sources are down.
- Untrusted text is fenced as `<evidence>` data. Quarantined documents never reach a model. External text is escaped before it is rendered.

---

## Run it

```bash
git clone https://github.com/Goyamjain06/Hack2Skill.git
cd Hack2Skill
pip install -r requirements.txt
# optional: enable Gemini
export GEMINI_API_KEY="your-key-from-aistudio.google.com"
streamlit run app.py
```

Command-line run (writes `outputs/forecasts.json` and `outputs/paper_portfolio.json`):

```bash
python scripts/run_desk.py                          # live data
python scripts/run_desk.py --shock rate_hike --shock fraud:INFY.NS --shock poison:TCS.NS
```

To try the Gemini debate locally, put `GEMINI_API_KEY = "..."` in `.streamlit/secrets.toml` (git-ignored) and run `python scripts/run_desk.py --deep INFY.NS`. It prints every Gemini claim and whether it passed the citation check, then runs the Gemini plain-language explanation (English and Hindi) and the Gemini second-opinion prompt-injection check live.

Tests (104 tests: guard, citations, Market Shock cases, risk, guardrails (promises rewritten, historical numbers untouched), calibration, live-data path with mocked providers, Gemini path with a fake LLM, NSE MCP client with a fake server, and robustness against partial or missing provider data). They run offline, with no network and no API key:

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check .        # lint (config in pyproject.toml)
```

### Deploy (Streamlit Community Cloud)

1. Go to share.streamlit.io and choose **New app**. Pick this repo, branch `main`, file `app.py`.
2. Open **Advanced settings → Secrets** and add `GEMINI_API_KEY = "..."`.
3. Click Deploy. (A `Dockerfile` is also included for Google Cloud Run.)

## Project structure

```
app.py                      Streamlit UI (desk, deep dive, live feed, portfolio, calibration)
research_desk/
  config.py                 universe, risk limits, sector sensitivities, disclaimers
  models.py                 typed data structures
  forecasting.py            quant signal + walk-forward calibration (Brier)
  pipeline.py               orchestrator + live feed items
  scenarios.py              Market Shock test items
  data/                     yfinance, news/RSS/NSE/RBI fetchers, NSE MCP client, passage store, fixtures
  agents/                   guard, researcher, debate, citations, judge, risk, explainer, guardrails, llm
scripts/run_desk.py         CLI: forecasts + paper portfolio to outputs/
tests/                      pytest suite (offline); CI in .github/workflows/tests.yml
```

## Limitations (stated honestly)

- Four-week relative returns are noisy. On live data the desk's own walk-forward backtest puts the quant signal at roughly coin-flip skill (the app shows the exact Brier score). That is expected for this horizon. It is why the signal is heavily shrunk, probabilities stay between 30% and 70%, and verified news, filings and macro events carry the rest.
- Sector rate sensitivities and stress shocks are **documented assumptions** (`config.py`), not fitted models.
- News coverage depends on free RSS feeds. NSE often blocks requests from cloud hosts.
- Historical Sharpe ratio and drawdown are in-sample replays of today's weights, not predictions.

## Team

- **Goyam Jain** — [@Goyamjain06](https://github.com/Goyamjain06)
- **Madhav Raj Gaur** — [@Madhavraj03](https://github.com/Madhavraj03)

---

*Signal Desk is an educational project. Nothing here is a recommendation to buy or sell any security. Talk to a SEBI-registered investment adviser before investing.*
