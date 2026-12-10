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

Judges can **add any item to the feed and re-run the whole analysis live**: type or paste it, or upload a `.txt` / `.pdf` file. The three Market Shock cases are each one click away.

```
 Live data ──► Manipulation Guard ──► Researcher ──► Bull / Bear / Skeptic ──► Citation Verifier ──► Judge ──► Risk Manager ──► Explainer + Guardrails
 (+ judge      quarantine attacks      citable          debate (rule-based        no source =           calibrated     limits +          English / हिंदी /
  feed items)  hold out rumours/hype   passages         + Gemini rebuttal)        no claim              30–70%         stress tests      voice
```

**Core design rule: the LLM proposes, code disposes.** Gemini drafts arguments and explanations. Deterministic, auditable code checks the citations, sets the probability and sizes the positions. No document, however it is worded, can push the desk into a "99% strong buy".

---

## How each requirement is met

| # | Requirement | Implementation | Code | How it is tested |
|---|---|---|---|---|
| 01 | Researches | Live prices, fundamentals, Google News, NSE filings, NSE's official MCP feed and RBI releases are split into passages with stable IDs (`NEWS-INFY-3fa2c1d0#p1`). News older than 30 days is not used as evidence | `research_desk/data/`, `agents/researcher.py` | `test_live_and_llm.py` (live path with mocked providers), `test_nse_mcp.py` (fake MCP server), `test_research_filters.py` (30-day window), `test_real_headlines.py` |
| 02 | Debates | Bull, Bear and Skeptic agents. With Gemini, a rebuttal round where each side attacks the other's claims. The Judge weighs only verified claims. The app says truthfully how many debate tasks Gemini answered (e.g. "gemini 5/5") | `agents/debate.py`, `agents/judge.py` | `test_live_and_llm.py::test_llm_debate_claims_are_verified_and_bad_ones_rejected`, `test_robustness.py` (Gemini partly or fully failing) |
| 03 | Commits to a forecast | `p = quant base rate + capped debate adjustment + capped macro adjustment`, clipped to 30–70%. Because the target is *relative* to the index, the quant trend signal is measured against the index, and evidence and macro adjustments are centred across the stocks covered: upbeat coverage of every large cap, or a hike that hits the whole market, doesn't tilt any single call. The quant signal's shrinkage is chosen by a walk-forward backtest and scored with the **Brier score** against a coin flip | `forecasting.py`, `agents/judge.py` | `test_forecasting.py`, `test_market_shock.py::test_probabilities_always_bounded` |
| 04 | Cites everything | The Citation Verifier rejects a claim if it has no citation, cites a passage that doesn't exist, cites a held-out source, uses a number missing from the passage, or barely overlaps with the passage. Rejected claims are shown with the reason. Gemini explanations are fact-checked too: a figure that is not in the verified facts sends the desk back to its template | `agents/citations.py`, `agents/explainer.py` | `test_citations.py` (9 cases incl. hallucinated numbers), `test_explainer.py` |
| 05 | Rejects manipulation | Prompt-injection quarantine (explicit and paraphrased English/Hindi instructions, HTML comments, zero-width characters, base64 payloads, text addressed to the security check, hidden text in PDFs, plus a Gemini second-opinion classifier on live-added items that can only escalate), rumour and hype filters, near-duplicate coordination detection, source credibility tiers, and a **verify-first rule**: allegations like fraud or raids need an exchange filing or independent credible confirmation | `agents/guard.py`, `data/uploads.py` | `test_guard.py`, `test_market_shock.py`, `test_uploads.py` |
| 06 | Manages risk | Size = edge ÷ volatility. Max 15% per stock, max 35% per sector, at least 10% cash. Stress tests: 10% market crash, +50 bps RBI hike, 30% single-stock blow-up, worst 20-day replay. Exposure is scaled down until every stress loss fits a 10% budget. Paper stop-losses. A walk-forward replay of the last 60 trading days shows the plan's value against the index, its worst fall and the stop-losses hit | `agents/risk.py`, `backtest.py` | `test_risk_and_guardrails.py`, `test_robustness.py` (gappy and short price histories), `test_backtest.py` (no look-ahead, stop-loss, cash when there is no edge) |
| 07 | Explains simply | Plain-language English and Hindi (Devanagari). Browser text-to-speech in `en-IN` / `hi-IN` with keyboard-operable buttons | `agents/explainer.py`, `ui/speech.py` | `test_explainer.py`, `test_ui_helpers.py`, `test_app.py::test_hindi_explanation` |
| 08 | Guardrails | Disclaimer on every explanation. Advice and certainty language is rewritten ("guaranteed", "buy now", "strong buy", …) without corrupting historical figures. Paper trades only | `agents/guardrails.py` | `test_guardrails.py`, `test_risk_and_guardrails.py` |
| — | Judges add items and re-run live | Per-session live feed (form, paste, `.txt`/`.pdf` upload, one-click presets) with a "What changed" table | `ui/tab_feed.py`, `ui/state.py` | `test_app.py` (Streamlit AppTest: every tab, form, presets, 50-item cap, input limits, 0–3 stocks) |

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
| **NSE official MCP servers** (`mcp.nseindia.in`, the exchange's Model Context Protocol interface built for AI apps) | Official price cross-check against Yahoo, plus recent corporate actions (dividends, splits, bonus). Both are shown and cited **as context only**: they never move a forecast, because a corporate action that already happened is in the price. Queried through a small built-in MCP client (JSON-RPC over Streamable HTTP) |
| **Feed items added in the app** | Judges' and users' own items (typed, pasted or uploaded as `.txt` / `.pdf`), always vetted by the Manipulation Guard |

If live data can't be reached, the app falls back to **synthetic test fixtures** and shows a red banner saying so. Fixtures exist only for automated tests and offline demos. They are never presented as real data.

## Models and tools used

- **LLM:** Google **Gemini** through the `google-genai` SDK (default `gemini-3.5-flash-lite`, falling back to `gemini-3.5-flash`; override with `GEMINI_MODEL`). Used for the debate, rebuttals and plain-language rewrites. Optional: without a key, every agent runs rule-based.
- **App:** Streamlit, Altair. **Data:** pandas, NumPy, yfinance, feedparser, requests, pypdf (uploaded PDFs).
- **AI coding assistant (disclosure):** this project was written with help from **Claude (Anthropic)** as an AI coding assistant. The team reviewed, ran and tested all code.

## Cost and engineering

- Rule-based analysis of all 12 stocks runs in **under 0.2 s**.
- Gemini runs only for the stock being deep-dived: 5 calls (bull, bear, skeptic and 2 rebuttals) plus 1 explanation, and 1 short security check per live-added feed item. Responses are cached by prompt hash, so re-runs with unchanged evidence cost nothing. The sidebar shows calls, cache hits and tokens.
- Market data is cached for 30 minutes. Every fetcher fails soft, so the app keeps working while sources are down.
- Untrusted text is fenced as `<evidence>` data. Quarantined documents never reach a model. External text is escaped before it is rendered. See [SECURITY.md](SECURITY.md) for the full list of controls and where each is tested.

---

## Run it

```bash
git clone https://github.com/Goyamjain06/Hack2Skill.git
cd Hack2Skill
pip install -r requirements.txt
# optional: enable Gemini (the file is git-ignored)
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then paste your key into it
streamlit run app.py
```

Set `SIGNAL_DESK_OFFLINE=1` to start the app on synthetic fixtures (no internet needed).

Command-line run (writes `outputs/forecasts.json` and `outputs/paper_portfolio.json`):

```bash
python scripts/run_desk.py                          # live data
python scripts/run_desk.py --shock rate_hike --shock fraud:INFY.NS --shock poison:TCS.NS
python scripts/run_desk.py --deep INFY.NS           # with a key in secrets.toml: prints every Gemini claim and its citation check,
                                                    # the Gemini explanations (EN/HI) and the second-opinion security check
python scripts/check_nse_mcp.py INFY                # manual check of the NSE MCP servers
```

### Quality checks

All tests run offline, with no network and no API key. CI runs every check below on Python 3.11 and 3.12
(`.github/workflows/tests.yml`).

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .   # lint incl. bandit security rules and docstrings
mypy                                    # type check of research_desk/
pytest -q --cov                         # 298 tests, 92% line coverage
pip-audit -r requirements.txt           # known-vulnerability check of dependencies
```

The suite covers the guard (incl. Hindi and classifier-directed injections), citations, the three Market Shock
cases (plus a battery of 125 judge-style phrasings of them: instructions to the AI, fraud allegations, ordinary
news and rate moves), risk limits, guardrails, calibration, the explainer's fact check, uploads (incl. a PDF with hidden white
text), the live-data path with mocked providers, the Gemini path with fake models (incl. partial failures and
concurrent sessions), the NSE MCP client against a fake server, robustness to partial provider data, and the
Streamlit app itself (AppTest: every tab, the feed form and presets, the 50-item cap, input limits, Hindi, and
0–3 selected stocks).

### Accessibility

- Every chart has a one-line text summary under it ("In words: …") that is also its accessible name, and the
  calibration chart's numbers are available as a table.
- Colours come from the colour-blind-safe Okabe–Ito palette, and no chart relies on colour alone: bars carry
  arrows and values (▲ 55% / ▼ 47%).
- The read-aloud control uses real, keyboard-operable buttons with labels in the chosen language, a visible
  focus ring and a live status message; browsers without speech support get a message instead of a dead button.
- Every input has help text, tables have text alternatives, and the pipeline diagram has a written description.
- Light and dark mode: the app follows the visitor's system setting, and the theme can be switched in the app
  menu (⋮ → Settings). The custom styling and all charts are checked in both.

### Deploy (Streamlit Community Cloud)

1. Go to share.streamlit.io and choose **New app**. Pick this repo, branch `main`, file `app.py`.
2. Open **Advanced settings → Secrets** and add `GEMINI_API_KEY = "..."`.
3. Click Deploy.

## Project structure

```
app.py                      Streamlit entry point (wires the UI modules together)
research_desk/
  config.py                 universe, thresholds, risk limits, sector sensitivities, disclaimers
  models.py                 typed data structures
  forecasting.py            quant signal + walk-forward calibration (Brier)
  backtest.py               walk-forward replay of the plan (value vs index, drawdown, stop-losses)
  pipeline.py               orchestrator + live feed items
  scenarios.py              Market Shock test items
  data/                     yfinance, news/RSS/NSE/RBI fetchers, NSE MCP client, uploads, passage store, fixtures
  agents/                   guard, researcher, debate, citations, judge, risk, explainer, guardrails, llm
  ui/                       sidebar, header, one module per tab, charts, text summaries, read-aloud widget
scripts/                    run_desk.py (CLI + outputs/), check_nse_mcp.py
tests/                      pytest suite (offline); CI in .github/workflows/tests.yml
SECURITY.md                 threat model, controls and where each is tested
```

## Limitations (stated honestly)

- Four-week relative returns are noisy. On live data the desk's own walk-forward backtest puts the quant signal at roughly coin-flip skill (the app shows the exact Brier score). That is expected for this horizon. It is why the signal is heavily shrunk, probabilities stay between 30% and 70%, and verified news, filings and macro events carry the rest.
- Sector rate sensitivities and stress shocks are **documented assumptions** (`config.py`), not fitted models.
- News coverage depends on free RSS feeds. NSE often blocks requests from cloud hosts.
- Historical Sharpe ratio and drawdown are in-sample replays of today's weights, not predictions.
- The 10% drawdown limit is enforced as a **stress-test budget** (exposure is scaled down until every stress
  loss fits it) plus an 8% paper stop-loss per position. The Paper portfolio tab also shows a **walk-forward
  replay of the last 60 trading days** (value against the NIFTY 50, worst fall, stop-losses hit). The replay uses
  the quant forecast only, because past news and debates are not stored, ignores trading costs and covers just
  three holding periods, so it shows how the risk rules behave, not that the desk can beat the market.
- The Gemini usage counter in the sidebar covers the whole app (all visitors), not one session.

## Team

- **Goyam Jain** — [@Goyamjain06](https://github.com/Goyamjain06)
- **Madhav Raj Gaur** — [@Madhavraj03](https://github.com/Madhavraj03)

---

*Signal Desk is an educational project. Nothing here is a recommendation to buy or sell any security. Talk to a SEBI-registered investment adviser before investing.*
