# Security

Signal Desk reads text it cannot trust (news, social posts, filings, items judges type or upload, and the
language model's own output) and shows the result to first-time investors. This page lists what is protected,
how, and where each control is tested.

## Secrets

- The only secret is the Gemini API key. It lives in **Streamlit Secrets** (deployed app) or in the git-ignored
  `.streamlit/secrets.toml` (local runs). `.streamlit/secrets.toml.example` shows the format; no real key is
  ever committed. There is no `.env` support.
- The key is read in one place (`research_desk/ui/resources.py`, `scripts/run_desk.py`) and is never logged,
  displayed or sent anywhere except to Google's Gemini API.
- Without a key the app still works: every agent has a rule-based version.

## Untrusted input and how it is contained

| Risk | Control | Code | Tested in |
|---|---|---|---|
| Prompt injection in news, posts or uploads | Pattern-based quarantine (English and Hindi, paraphrases, HTML comments, zero-width text, base64, and text addressed to the security check itself) before any model sees the document | `agents/guard.py` | `tests/test_guard.py`, `tests/test_market_shock.py`, `tests/test_shock_battery.py` (125 phrasings, incl. Hinglish and Hindi, with a false-alarm check on ordinary news) |
| A document that tries to talk the AI classifier into calling it safe | The Gemini second opinion only checks items the rules accepted, and can only **escalate** to quarantine, never release one. Quarantined text is never sent to a model | `ManipulationGuard.llm_second_opinion` | `tests/test_guard.py::test_a_fooled_classifier_cannot_release_a_quarantined_document` |
| Hidden text in a PDF | Uploaded PDFs are converted to text (white-on-white text included) and reviewed like any other item | `data/uploads.py` | `tests/test_uploads.py::test_hidden_instruction_in_pdf_is_quarantined` |
| Model invents facts or numbers | Every claim must cite passages and every number must appear there; explanations containing figures that are not in the verified facts are replaced by the template | `agents/citations.py`, `agents/explainer.py` | `tests/test_citations.py`, `tests/test_explainer.py` |
| Model or document pushes an extreme call | Probabilities and position sizes are computed by code, clipped to 30–70%; the model only proposes arguments | `agents/judge.py`, `agents/risk.py` | `tests/test_market_shock.py` |
| Advice or promise language | Guardrails rewrite "guaranteed", "buy now", "strong buy" and similar; disclaimers on every explanation | `agents/guardrails.py` | `tests/test_guardrails.py`, `tests/test_risk_and_guardrails.py` |
| Cross-site scripting | External text is escaped before HTML rendering; the read-aloud widget's template is fixed and its text is inserted as an escaped JSON string, written with `textContent` | `ui/tab_deep.py`, `ui/speech.py` | `tests/test_ui_helpers.py::test_script_breakout_is_impossible` |
| Resource abuse on the shared demo | Length limits on every input (300 / 80 / 5,000 / 500 characters), at most 50 added items per session, uploads limited to .txt/.pdf, 2 MB, 20 pages, 20,000 characters; market data cached for 30 minutes; Gemini runs for one stock only and caches identical prompts | `ui/tab_feed.py`, `data/uploads.py`, `config.py` | `tests/test_app.py`, `tests/test_uploads.py` |
| One judge's items affecting another | The live feed is stored per browser session | `ui/state.py` | `tests/test_app.py` |
| Real trading | None exists: paper trades only, no broker code, no order routing | — | — |

Evidence given to Gemini is fenced inside `<evidence>` tags with angle brackets neutralised, and the system
prompt tells the model to treat it as data, never as instructions (`agents/llm.py`).

## Supply chain

- `streamlit` is pinned; development tools are pinned exactly in `requirements-dev.txt`.
- CI (`.github/workflows/tests.yml`) runs on Python 3.11 and 3.12: ruff (including the bandit `S` security
  rules), ruff format, mypy, the full offline test suite with a coverage floor of 85%, and **pip-audit** against
  `requirements.txt`.

## Known limitations

- Pattern matching can miss a novel phrasing; the Gemini second opinion and the verify-first rule for
  high-impact claims are the second and third layers, not a guarantee.
- The Gemini usage counter in the sidebar covers the whole app (all visitors), not one session.
- The public demo has no login, so anyone with the link uses the team's Gemini quota (limited by the controls
  above).

## Reporting a vulnerability

Please open a private security advisory on the GitHub repository (Security → Advisories → Report a
vulnerability) or contact the maintainers listed in the README. Do not include API keys in reports.
