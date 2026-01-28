import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

input  = "../data/traffic.csv"
output = "../data/traffic_interpolated_5min.csv"
timezone = "Europe/Warsaw"
TARGET = "in_traffic_AVERAGE"

data = pd.read_csv(input)
data["date"] = pd.to_datetime(data["timestamp"], unit="s", utc=True).dt.tz_convert(timezone)

traffic_cols = ["in_traffic_MIN", "in_traffic_MAX", "in_traffic_AVERAGE"]
for c in traffic_cols:
    data[c] = pd.to_numeric(data[c], errors="coerce")

dfi = data.set_index("date").sort_index()
idx5 = pd.date_range(dfi.index.min(), dfi.index.max(), freq="5min", tz=timezone)

base = dfi[traffic_cols].replace(0, np.nan)

interp = (
    base.reindex(idx5)
        .interpolate(method="time")
        .ffill()
        .bfill()
)

# 5) PRZESKALOWANIE do danych podobnych do tych podanych na eportalu (0-250GB)
interp[traffic_cols] = 20*interp[traffic_cols] / 100000

# ===== WYKRES =====
s = interp[TARGET]
x_plot = s.index.tz_localize(None)
fig, ax = plt.subplots(figsize=(12, 5), dpi=120)
ax.plot(x_plot, s.values)
ax.set_xlabel("Dzień")
ax.set_ylabel(f"{TARGET} (x1e6)")
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
fig.autofmt_xdate()
ax.set_xlim(x_plot.min().floor("D"), x_plot.max().ceil("D"))
plt.tight_layout()
plt.show()

# 6) Zapis
out = interp.copy()

# timestamp
out["timestamp"] = (out.index.tz_convert("UTC").astype("int64") // 10**9)


out["date"] = out.index.tz_localize(None).strftime("%Y-%m-%d %H:%M:%S")

out = out.reset_index(drop=True)
out = out[["timestamp", "date"] + traffic_cols]

out.to_csv(output, index=False)
print(f"Zapisano: {output} (wiersze: {len(out)})")
