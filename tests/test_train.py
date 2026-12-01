import numpy as np
import pandas as pd

from forecast.train import fit_lr


def test_fit_lr_recovers_line_and_handles_nan():
    x = np.arange(20.0)
    df = pd.DataFrame({"x": x, "gap": np.where(x % 3 == 0, np.nan, 1.0), "y": 2 * x + 5, "IsHoliday": x % 5 == 0})
    pred = fit_lr(df, ["x", "gap"]).predict(df[["x", "gap"]])
    assert np.allclose(pred, df["y"], atol=1e-6)
