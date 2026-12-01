"""Export pipeline outputs for the static site: `uv run python -m forecast.site` -> site/data.js.

data.js (not .json) so site/index.html and site/app.html work from file:// without a server.
"""
import json
from pathlib import Path

import pandas as pd

from .data import RAW_DIR
from .metrics import fairness_by_group

ROOT = Path(__file__).resolve().parents[2]
OUT, SITE = ROOT / "outputs", ROOT / "site"


def best_model(metrics: pd.DataFrame) -> str:
    t = metrics[(metrics["window"] == "test_2012") & (metrics["model"] != "stock_coverage")]
    return t.sort_values("WMAE").iloc[0]["model"]


def main():
    metrics = pd.read_csv(OUT / "metrics.csv")
    params = json.loads((OUT / "best_params.json").read_text())
    preds = pd.read_parquet(OUT / "predictions.parquet")
    best = best_model(metrics)

    test = preds[preds["window"] == "test_2012"].sort_values(["Store", "Dept", "Date"])
    dates = sorted(test["Date"].dt.strftime("%Y-%m-%d").unique())
    series = {}
    for (s, d), g in test.groupby(["Store", "Dept"]):
        idx = g["Date"].dt.strftime("%Y-%m-%d").map(dates.index).tolist()
        series[f"{s}-{d}"] = {
            "i": idx,  # some series miss weeks: positions into `dates`
            "a": g["Weekly_Sales"].round(0).tolist(),
            "p": g[f"pred_{best}"].clip(lower=0).round(0).tolist(),
            "u": g["stock_upper"].round(0).tolist(),
            "h": g["IsHoliday"].astype(int).tolist(),
        }
    stores = pd.read_csv(RAW_DIR / "stores.csv")[["Store", "Type"]]
    fairness = fairness_by_group(test.merge(stores, on="Store"), "Type", f"pred_{best}")
    data = {
        "best": best,
        "fairness": fairness,
        "params": params,
        "metrics": json.loads(metrics.to_json(orient="records")),
        "dates": dates,
        "series": series,
    }
    SITE.mkdir(exist_ok=True)
    (SITE / "data.js").write_text("window.DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"best model: {best}  series: {len(series)}  -> {SITE / 'data.js'}")


if __name__ == "__main__":
    main()
