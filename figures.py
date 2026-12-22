"""The three figures of the study, drawn from the numbers analysis.py worked out. Needs matplotlib."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot

import analysis
from analysis import BEST_OF, GROUPS

SURFACE, INK, SOFT, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MAIN, SECOND, QUIET = "#257de0", "#f47230", "#b9b9b9"
TITLES = {"gsm8k": "GSM8K, 1,319 questions", "mmlu_pro": "MMLU-Pro, 1,000 questions"}

pyplot.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11,
    "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": AXIS,
    "axes.linewidth": 1, "axes.titlesize": 12, "axes.titlelocation": "left", "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "svg.hashsalt": "noise-study", "xtick.major.size": 0, "ytick.major.size": 0})


def panels(count: int, size: tuple):
    figure, axes = pyplot.subplots(1, count, figsize=size, squeeze=False, layout="constrained")
    for axis in axes[0]:
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.set_axisbelow(True)
    return figure, axes[0]


def save(figure, folder: Path, name: str) -> None:
    for kind in ("svg", "png"):
        figure.savefig(folder / f"{name}.{kind}", dpi=200, metadata={"Date": None} if kind == "svg" else {"Software": None})
    pyplot.close(figure)


def runs(plans: list, folder: Path) -> None:
    """Every run as one dot, one row a model, best mean on top."""
    tests = sorted({plan.test for plan in plans})
    figure, axes = panels(len(tests), (5.2 * len(tests), 4.4))
    for axis, test in zip(axes, tests):
        mine = {arm: {plan.model: [float(score) * 100 for score in plan.scores] for plan in plans if (plan.test, plan.arm) == (test, arm)}
                for arm in ("main", "greedy")}
        order = sorted(mine["main"], key=lambda model: sum(mine["main"][model]) / len(mine["main"][model]))
        for row, model in enumerate(order):
            for arm, color, shift in (("main", MAIN, 0.13 if mine["greedy"] else 0), ("greedy", SECOND, -0.17)):
                scores = mine[arm].get(model)
                if scores:
                    axis.plot([min(scores), max(scores)], [row + shift] * 2, color=color, alpha=0.3, linewidth=2, zorder=2)
                    axis.scatter(scores, [row + shift] * len(scores), s=34, color=color, alpha=0.75, edgecolors=SURFACE,
                                 linewidths=0.8, zorder=3, label={"main": "temperature 0.7", "greedy": "temperature 0"}[arm] if row == 0 else None)
        axis.set_yticks(range(len(order)), order, color=INK)
        axis.set_ylim(-0.6, len(order) - 0.4)
        axis.grid(axis="x", color=GRID, linewidth=1)
        axis.set_xlabel("Questions passed, %")
        axis.set_title(TITLES.get(test, test))
        if mine["greedy"]:
            axis.legend(frameon=False, loc="lower right", labelcolor=SOFT, handletextpad=0.2)
    save(figure, folder, "runs")


def best_of(result: dict, folder: Path) -> None:
    """Points gained by picking the best of N runs: every model in gray, the mean of the models in color."""
    rows = [row for row in result["best_of"] if row["arm"] == "main"]
    tests = sorted({row["test"] for row in rows})
    figure, axes = panels(len(tests), (4.6 * len(tests), 3.8))
    steps = [1, *BEST_OF]
    lines = {test: [[0.0, *(float(row[str(n)]) * 100 for n in BEST_OF)] for row in rows
                    if row["test"] == test and row[str(BEST_OF[-1])] is not None] for test in tests}
    top = max((max(line) for found in lines.values() for line in found), default=1) * 1.12
    for axis, test in zip(axes, tests):
        for index, line in enumerate(lines[test]):
            axis.plot(range(len(steps)), line, color=QUIET, linewidth=1.5, label="each model" if index == 0 else None)
        if lines[test]:
            middle = [sum(values) / len(values) for values in zip(*lines[test])]
            axis.plot(range(len(steps)), middle, color=MAIN, linewidth=2.5, marker="o", markersize=8, markeredgecolor=SURFACE,
                      markeredgewidth=1.5, label="mean of the models", zorder=3)
            axis.annotate(f"+{middle[-1]:.1f}", (len(steps) - 1, middle[-1]), (8, -4), textcoords="offset points", color=INK)
        axis.set_xticks(range(len(steps)), steps)
        axis.set_ylim(0, top)
        axis.grid(axis="y", color=GRID, linewidth=1)
        axis.set_xlabel("Runs to pick the best from")
        axis.set_title(TITLES.get(test, test))
    axes[0].set_ylabel("Points added to the mean score")
    if lines[tests[0]]:
        axes[0].legend(frameon=False, loc="upper left", labelcolor=SOFT)
    save(figure, folder, "best_of_n")


def gates(result: dict, folder: Path) -> None:
    """How often each release rule blocks: the mean over models and tests, and the lowest and highest of them."""
    figure, axes = panels(2, (9.6, 3.9))
    names = {"exact": ("any drop (0.2)", SECOND), "noise": ("noise rule (0.3)", MAIN)}
    for axis, kind, title in zip(axes, ("same", "weaker"), ("Nothing changed: false alarms", "A weaker model: caught")):
        for rule, (label, color) in names.items():
            silent = {size for size in GROUPS if all(row[rule] is None or row[rule]["unknown"] == row["draws"]
                                                     for row in result["gates"] if (row["kind"], row["size"]) == (kind, size))}
            found = {size: [row[rule]["worse"] / row["draws"] * 100 for row in result["gates"]
                            if (row["kind"], row["size"]) == (kind, size) and row[rule] is not None] for size in GROUPS}
            places = [index for index, size in enumerate(GROUPS) if found[size] and size not in silent]
            shares = [found[GROUPS[index]] for index in places]
            if not shares:
                continue
            axis.fill_between(places, [min(share) for share in shares], [max(share) for share in shares], color=color, alpha=0.12, linewidth=0)
            axis.plot(places, [sum(share) / len(share) for share in shares], color=color, linewidth=2.5, marker="o", markersize=8,
                      markeredgecolor=SURFACE, markeredgewidth=1.5, label=label, zorder=3)
        axis.set_xticks(range(len(GROUPS)), GROUPS)
        axis.set_ylim(0, 103)
        axis.grid(axis="y", color=GRID, linewidth=1)
        axis.set_xlabel("Runs on each side")
        axis.set_title(title)
    axes[0].axhline(3.5, color=SOFT, linewidth=1.5, dashes=(6, 4), zorder=1)      # 2.5% and 1%: the noise rule's budget for a pass rate
    axes[0].annotate("3.5%, the limit of the noise rule", (len(GROUPS) - 1, 3.5), (0, 5), textcoords="offset points", ha="right", color=SOFT)
    axes[0].set_ylabel("Releases called worse, %")
    axes[0].legend(frameon=False, loc="upper left", labelcolor=SOFT)
    figure.supxlabel("Line: mean over models and tests. Shade: lowest to highest. No point: the rule asks for more runs.", fontsize=9, color=SOFT)
    save(figure, folder, "gates")


def draw(plans: list, result: dict, folder: Path) -> None:
    runs(plans, folder)
    best_of(result, folder)
    gates(result, folder)
