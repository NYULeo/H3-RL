"""The curves of a GRPO run as one picture, from the same ``metrics.jsonl`` as ``h3miles.tools.progress``.

    python -m h3miles.tools.plot /abs/runs/grpo/my_run            # writes my_run/curves.png
    python -m h3miles.tools.plot /abs/runs/grpo/my_run --out /abs/curves.png

Reads files only: safe during the run, and just as good after it. Top left is the panel to judge the run by (the same
held-out clips and seeds every time); the training reward below it moves with whichever prompts a step draws.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .progress import PARTS, eval_scores, read

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
COLORS = {"total": "#257de0", "geometry": "#257de0", "appearance": "#f47230", "leakage": "#00b894"}
SMOOTH = 5  # steps in the moving average


def series(rows: dict[int, dict], key: str) -> tuple[list[int], list[float]]:
    steps = [s for s in sorted(rows) if rows[s].get(key) is not None]
    return steps, [float(rows[s][key]) for s in steps]


def moving_average(values: list[float], width: int = SMOOTH) -> list[float]:
    """Mean of the last ``width`` values (fewer at the start)."""
    return [sum(values[max(0, i + 1 - width) : i + 1]) / min(i + 1, width) for i in range(len(values))]


def evaluations(data: dict) -> tuple[list[int], list[dict[str, float]]]:
    """x = training steps finished. miles logs the evaluation before training as step 0, the one after step n as n."""
    steps = sorted(data["eval"])
    return [s + 1 if s else 0 for s in steps], [eval_scores(data["eval"][s]) for s in steps]


def draw(data: dict, title: str):
    try:
        import matplotlib
    except ImportError as error:
        raise SystemExit("matplotlib is not installed: pip install matplotlib") from error
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.6), dpi=150, facecolor=SURFACE)
    x_eval, evals = evaluations(data)
    rollout = data["rollout"]

    def panel(ax, name: str, note: str, xlabel: str = "training step") -> None:
        ax.set_title(f"{name}\n", loc="left", fontsize=12, fontweight="bold")
        ax.text(0, 1.025, note, transform=ax.transAxes, fontsize=9, color=MUTED)
        ax.set_xlabel(xlabel)
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        ax.xaxis.get_major_locator().set_params(integer=True)
        for side, spine in ax.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color(GRID)
        if not ax.lines:
            ax.text(0.5, 0.5, "no data yet", transform=ax.transAxes, ha="center", color=MUTED)

    def line(ax, x, y, color: str, label: str | None = None, dots: bool = False) -> None:
        style = {"marker": "o", "markersize": 8, "markeredgecolor": SURFACE, "markeredgewidth": 2} if dots else {}
        ax.plot(x, y, color=color, linewidth=2, solid_capstyle="round", solid_joinstyle="round", label=label, **style)

    def legend(ax) -> None:
        if ax.get_legend_handles_labels()[1]:
            ax.margins(y=0.3)
            ax.legend(loc="upper left", frameon=False, fontsize=9, ncols=1, borderaxespad=0.2)

    ax = axes[0, 0]
    points = [(x, e["total"]) for x, e in zip(x_eval, evals, strict=True) if "total" in e]
    if points:
        line(ax, *zip(*points, strict=True), COLORS["total"], dots=True)
        ax.margins(x=0.08, y=0.2)
        for i in {0, len(points) - 1}:  # on the side the line does not go to
            rises = points[min(i + 1, len(points) - 1)][1] > points[max(i - 1, 0)][1]
            up = rises if i else not rises
            where = {"xytext": (0, 10 if up else -10), "va": "bottom" if up else "top", "ha": "center"}
            ax.annotate(f"{points[i][1]:.4f}", points[i], textcoords="offset points", fontsize=9, **where)
    panel(ax, "Held-out clips: total score", "same clips and seeds every time; 0 = before training", "steps finished")

    ax = axes[0, 1]
    for part in PARTS:
        pts = [(x, e[part]) for x, e in zip(x_eval, evals, strict=True) if part in e]
        if pts:
            label = f"{part}  {pts[0][1]:.3f} to {pts[-1][1]:.3f}"
            line(ax, [x for x, _ in pts], [y - pts[0][1] for _, y in pts], COLORS[part], label, dots=True)
    if ax.lines:
        ax.axhline(0, color=MUTED, linewidth=1.5, dashes=(4, 2.7), zorder=1)
    legend(ax)
    panel(ax, "Held-out clips: change of each reward", "difference from before training", "steps finished")

    ax = axes[0, 2]
    x, y = series(rollout, "rollout/reward/group_std_avg")
    if x:
        line(ax, x, y, COLORS["total"])
        ax.set_ylim(0, max(y) * 1.2)
    panel(ax, "Spread within the 8 versions", "standard deviation of the total; near 0 = nothing to learn from")

    ax = axes[1, 0]
    x, y = series(rollout, "rollout/reward/raw_mean")
    if x:
        ax.plot(x, y, "o", color=COLORS["total"], alpha=0.35, markersize=5, markeredgewidth=0, label="each step")
        line(ax, x, moving_average(y), COLORS["total"], f"average of {SMOOTH} steps")
    legend(ax)
    panel(ax, "Training clips: total score", "different clips every step, so single steps are noisy")

    ax = axes[1, 1]
    for part in PARTS:
        x, y = series(rollout, f"rollout/reward/{part}_mean")
        if x:
            line(ax, x, moving_average(y), COLORS[part], part)
    legend(ax)
    panel(ax, "Training clips: each reward", f"average of {SMOOTH} steps")

    ax = axes[1, 2]
    x, y = series(data["train"], "train/log_prob_mean_abs_diff")
    if x:
        # the first update of a step still sees the policy that made the videos, the second does not: average the two
        y = [1e6 * v for v in moving_average(y, 2)]
        line(ax, x, y, COLORS["total"])
        ax.set_ylim(0, max(y) * 1.2)
    panel(ax, "Size of the updates", "mean |change of log-probability|, in millionths", "update (2 per step)")

    head = f"{title}: {max(rollout) + 1 if rollout else 0} steps"
    if len(points) > 1:
        head += f", held-out score {points[0][1]:.4f} to {points[-1][1]:.4f} ({points[-1][1] - points[0][1]:+.4f})"
    fig.suptitle(head, x=0.012, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2.5, w_pad=2.5)
    return fig


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="the run folder (or its metrics.jsonl)")
    p.add_argument("--out", default="", help="default: curves.png next to metrics.jsonl")
    a = p.parse_args(argv)
    path = Path(a.run)
    path = path / "metrics.jsonl" if path.is_dir() else path
    if not path.exists():
        raise SystemExit(f"{path} does not exist")
    out = Path(a.out) if a.out else path.parent / "curves.png"
    draw(read(path), path.resolve().parent.name).savefig(out, facecolor=SURFACE)
    print(f"wrote {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
