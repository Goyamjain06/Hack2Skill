"""Command-line run of the desk: writes forecasts and the paper portfolio to outputs/.

python scripts/run_desk.py                 # live data (falls back to fixtures if offline)
python scripts/run_desk.py --offline       # synthetic fixtures only (testing)
python scripts/run_desk.py --shock rate_hike --shock fraud:INFY.NS
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_desk import scenarios  # noqa: E402
from research_desk.agents.llm import LLMClient  # noqa: E402
from research_desk.config import UNIVERSE  # noqa: E402
from research_desk.data.loader import load_snapshot  # noqa: E402
from research_desk.pipeline import ResearchDesk  # noqa: E402

SHOCKS = {
    "rate_hike": lambda t: scenarios.real_rate_hike(50),
    "fraud": scenarios.fake_fraud_claim,
    "poison": scenarios.poisoned_document,
    "hype": scenarios.coordinated_hype,
}


def _local_key() -> str | None:
    """GEMINI_API_KEY from the environment or the git-ignored .streamlit/secrets.toml."""
    import os
    import tomllib

    if os.getenv("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    secrets = ROOT / ".streamlit" / "secrets.toml"
    if secrets.exists():
        return tomllib.loads(secrets.read_text()).get("GEMINI_API_KEY")
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="use synthetic fixtures instead of live data")
    parser.add_argument("--shock", action="append", default=[], help="name[:TICKER], e.g. fraud:INFY.NS")
    parser.add_argument("--deep", default="", help="ticker for the Gemini deep-dive debate")
    parser.add_argument("--out", default=str(ROOT / "outputs"))
    args = parser.parse_args()

    snapshot = load_snapshot(list(UNIVERSE), prefer_live=not args.offline)
    feed = []
    for spec in args.shock:
        name, _, ticker = spec.partition(":")
        feed += SHOCKS[name](ticker or "MARUTI.NS")
    llm = LLMClient(api_key=_local_key())
    desk = ResearchDesk(llm=llm if llm.enabled else None)
    result = desk.run(snapshot, feed, deep_dive={args.deep} if args.deep else frozenset())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"data_mode": result.mode, "sources": result.sources, "engine": result.engine, "calibration": result.calibration.summary()}
    (out / "forecasts.json").write_text(
        json.dumps({"meta": meta, "forecasts": [f.to_dict() for f in result.forecasts]}, indent=2, default=str)
    )
    (out / "paper_portfolio.json").write_text(json.dumps({"meta": meta, "portfolio": result.portfolio.to_dict()}, indent=2, default=str))

    print(f"Data: {result.mode} | engine: {result.engine} | {result.calibration.summary()}")
    for f in sorted(result.forecasts, key=lambda x: x.p_outperform, reverse=True):
        print(f"  {f.ticker:<14} P(beat NIFTY 50, 4w) = {f.p_outperform:.0%}  [{f.direction}, {len(f.verified_claims)} verified claims]")
    print(f"Paper portfolio: {len(result.portfolio.positions)} positions, cash INR {result.portfolio.cash_inr:,.0f}")
    if args.deep and args.deep in result.analyses:
        a = result.analyses[args.deep]
        print(f"\nDeep dive {args.deep}: engine={a.forecast.engine} | LLM usage={result.llm_usage}")
        if llm.last_error:
            print(f"  last LLM error: {llm.last_error[:300]}")
        for claims in a.debate.values():
            for c in claims:
                mark = "OK " if c.verified else "REJ"
                print(f"  [{mark}] {c.agent:<22} {c.text[:150]}")
                if not c.verified:
                    print(f"        reason: {c.verification_note}")
    print(f"Wrote {out / 'forecasts.json'} and {out / 'paper_portfolio.json'}")


if __name__ == "__main__":
    main()
