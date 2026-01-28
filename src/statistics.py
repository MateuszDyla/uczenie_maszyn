import numpy as np
import pandas as pd

df = pd.read_csv("../data/test_with_predictions (4).csv")

y_col = "in_traffic_AVERAGE"
pred_cols = {
    "RF": "RandomForest",
    "HGBR": "HGBR",
    "XGB": "XGB_prediction",
    "Ridge": "ridge",
}

# === COMPUTE ===
rows = []
for model_name, pred_col in pred_cols.items():
    tmp = df[[y_col, pred_col]].dropna()
    y_true = tmp[y_col].to_numpy(dtype=float)
    y_pred = tmp[pred_col].to_numpy(dtype=float)

    diff = y_pred - y_true
    under = diff < 0
    over  = diff > 0

    pct_under_cases = 100.0 * under.mean()
    pct_over_cases  = 100.0 * over.mean()

    mean_under_units = (y_true[under] - y_pred[under]).mean() if under.any() else 0.0
    mean_over_units  = (y_pred[over] - y_true[over]).mean()  if over.any()  else 0.0

    nonzero = y_true != 0
    under_pct_vals = ((y_true - y_pred) / y_true) * 100.0
    over_pct_vals  = ((y_pred - y_true) / y_true) * 100.0

    mean_under_pct = under_pct_vals[under & nonzero].mean() if np.any(under & nonzero) else 0.0
    mean_over_pct  = over_pct_vals[over  & nonzero].mean() if np.any(over  & nonzero) else 0.0

    rmse = np.sqrt(np.mean(diff ** 2))
    max_error = np.max(np.abs(diff))

    rows.append({
        "model": model_name,
        "% niedoszacowań (przypadki)": pct_under_cases,
        "Śr. niedosz. [j.]": mean_under_units,
        "Śr. niedosz. [%]": mean_under_pct,
        "% przeszacowań (przypadki)": pct_over_cases,
        "Śr. przesz. [j.]": mean_over_units,
        "Śr. przesz. [%]": mean_over_pct,
        "RMSE": rmse,
        "Max Error": max_error,
        "n": len(tmp),
    })

summary = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)

# zaokrąglenie pod tabelę
summary_rounded = summary.copy()
for c in summary_rounded.columns:
    if c not in ("model", "n"):
        summary_rounded[c] = summary_rounded[c].astype(float).round(3)

print(summary_rounded.to_string(index=False))

# === EXPORT CSV ===
out_csv = "model_over_under_units_and_percent.csv"
summary_rounded.to_csv(out_csv, index=False, encoding="utf-8-sig")
print("Saved:", out_csv)

