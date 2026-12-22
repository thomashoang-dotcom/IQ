"""Plot the rental proof reuse study from the two archived session summaries."""
from pathlib import Path
from statistics import mean
import csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

folder = Path(__file__).resolve().parent
data = folder.parent / "orders" / "measured"
with (data/"cases.csv").open(newline="") as stream:
    sessions = list(csv.DictReader(stream))
with (data/"summary.csv").open(newline="") as stream:
    summaries = list(csv.DictReader(stream))

# The attempt-zero point is the precomputed range screen for each interview.
initial = {row["case_id"]: int(row["range_rows"])/int(row["n"]) for row in sessions}
assert len(initial) == 54
points = {}
for row in summaries:
    key = (row["unit"], int(row["budget"]), row["arm"])
    chosen = [r for r in sessions if (r["unit"], int(r["budget"]), r["arm"]) == key]
    assert len(chosen) == 54 == int(row["sessions"])
    avg = mean(int(r["retained"])/int(r["n"]) for r in chosen)
    assert abs(avg - float(row["mean_fraction"])) < 1e-12
    points[key] = avg * 100

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.0, "pdf.fonttype": 42,
    "text.color": "#1d242c", "axes.labelcolor": "#1d242c",
    "axes.edgecolor": "#78818a", "axes.linewidth": 0.65,
    "xtick.color": "#1d242c", "ytick.color": "#1d242c",
    "axes.spines.top": False, "axes.spines.right": False,
})
# Hollow and solid markers remain distinct at endpoints where the curves nearly meet.
styles = {
    "dom_up": ("Dominance, low first", "#135897", "s", 5.2, "none", (0, (4, 1.8))),
    "dom_down": ("Dominance, high first", "#a03630", "^", 4.6, "none", (1, (1.5, 1.5))),
    "box_up": ("Ceiling, low first", "#613291", "D", 3.7, "#613291", "-"),
    "box_down": ("Ceiling, high first", "#007054", "o", 3.0, "#007054", (0, (5, 1.6, 1, 1.6))),
}
for arm in styles:
    points["LP", 0, arm] = 100 * mean(initial.values())

fig, axes = plt.subplots(1, 2, figsize=(7, 2))
fig.subplots_adjust(left=.082, right=.98, top=.84, bottom=.24, wspace=.16)
panels = [
    (axes[0], "LP", [0, 4, 12, 36], (-1.25, 37.5), "(a)  Attempt cap"),
    (axes[1], "ms", [50, 100, 200, 400], (35, 416), "(b)  Elapsed time budget (ms)"),
]
for ax, unit, x, bounds, title in panels:
    ax.set(xlim=bounds, ylim=(47, 76.5), xticks=x, yticks=[50, 55, 60, 65, 70, 75])
    ax.set_xlabel(title, labelpad=3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d7dde2", linewidth=.55)
    ax.tick_params(axis="x", length=2.3, width=.7, pad=2)
    ax.tick_params(axis="y", length=0, pad=3)
    for arm in ["box_up", "box_down", "dom_up", "dom_down"]:
        label, color, marker, size, face, dash = styles[arm]
        y = [points[unit, k, arm] for k in x]
        ax.plot(x, y, linewidth=1.35, color=color, linestyle=dash, zorder=2)
        ax.plot(x, y, ls="none", marker=marker, markersize=size, mfc=face,
                color=color, markeredgewidth=1.0, zorder=3,
                markevery=range(1 if unit=="LP" else 0,len(x)))
    if unit == "LP":   # The four arms start at exactly the same range-only point.
        ax.plot(0, points["LP", 0, "dom_up"], "o", color="#333a43", markersize=3.4)
axes[0].set_ylabel("Mean retained (%)", labelpad=3)
handles = [Line2D([], [], label=lab, color=c, marker=mark, markersize=ms,
                  mfc=face, linestyle=ls, linewidth=1.35, markeredgewidth=1.)
           for lab,c,mark,ms,face,ls in styles.values()]
legend = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .99),
                    frameon=False, borderaxespad=0, ncol=4, handlelength=2,
                    handletextpad=.45, columnspacing=1.2)
fig.canvas.draw()
assert legend.get_window_extent().width < fig.bbox.width
for ext in ["pdf","png"]:
    fig.savefig(folder / ("orders." + ext), dpi=300)
