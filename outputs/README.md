# Outputs

`forecasts.json` and `paper_portfolio.json` are produced from **live** market data by

```bash
python scripts/run_desk.py
```

or downloaded from the app's **Paper portfolio** tab. Files generated in offline/fixture
mode are tagged `"data_mode": "offline-fixture"` and must not be read as real forecasts.
