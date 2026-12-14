"""Warming by station and variable, from the period means in the report (Tables 1-3)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

here = Path(__file__).parent
df = pd.read_csv(here / "period_means.csv")


def change(g: pd.DataFrame, start: str) -> pd.Series:
    g = g.set_index("period")
    return g.loc["1991-2020", ["tmin_c", "tmax_c", "tmean_c"]] - g.loc[start, ["tmin_c", "tmax_c", "tmean_c"]]


coast = {s: change(g, "1971-2000") for s, g in df[df.station != "Albacete"].groupby("station")}
recent = {s: change(g, "1981-2010") for s, g in df.groupby("station")}

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
labels = ["Minimum", "Maximum", "Mean"]
colors = {"Alicante": "tab:red", "Alicante-Elche Airport": "tab:orange", "Albacete": "tab:blue"}
for ax, data, title in [
    (axes[0], coast, "Coastal stations, 1971–2000 → 1991–2020"),
    (axes[1], recent, "All stations, 1981–2010 → 1991–2020"),
]:
    names = [n for n in colors if n in data]
    x = np.arange(len(labels))
    w = 0.8 / len(names)
    for i, name in enumerate(names):
        vals = data[name].to_numpy()
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * w, vals, w, label=name, color=colors[name])
        ax.bar_label(bars, fmt="%+.2f", fontsize=8)
    ax.set(xticks=x, xticklabels=labels, title=title)
    ax.legend(frameon=False, fontsize=8)
axes[0].set_ylabel("Warming (°C)")
fig.tight_layout()
fig.savefig(here / "figures" / "warming_by_station.png", dpi=140)
