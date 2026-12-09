"""Plot the final four Numeric Responses questions for each system.

Install dependencies:
    python -m pip install matplotlib pandas numpy openpyxl

Run with the workbook in your Downloads folder (the default):
    python plot_post_questionnaire.py

Or supply a workbook and output path:
    python plot_post_questionnaire.py "User Study (Responses) (1).xlsx" --output ratings.png

Each bar is the mean of one question across respondents. Error bars show
plus/minus one SAMPLE standard deviation (ddof=1), not standard error.
Blank responses are omitted separately for each question.
"""

import argparse
from pathlib import Path

import matplotlib

# Save reliably without opening a graphical window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CATEGORIES = ["Effectiveness", "Predictability", "Skill Alignment", "Satisfaction"]
SYSTEM_COLORS = {"Baseline": "#D62728", "SkillComposer": "#1F77B4"}
QUESTION_MARKERS = ["effective", "predict", "aligned", "satisfaction"]


def read_ratings(workbook):
    """Return category means, sample SDs, and response counts for each system."""
    data = pd.read_excel(workbook, sheet_name="Numeric Responses", engine="openpyxl")
    results = {}
    for system in SYSTEM_COLORS:
        columns = [c for c in data.columns if str(c).startswith(f"{system} [")][-4:]
        # In the supplied workbook these are K:N and Y:AB, respectively.
        if len(columns) != 4 or not all(
            marker in str(column).lower()
            for marker, column in zip(QUESTION_MARKERS, columns)
        ):
            raise ValueError(f"Could not identify the final four rating questions for {system}.")

        ratings = data.loc[:, columns].apply(pd.to_numeric, errors="raise")
        ratings.columns = CATEGORIES
        counts = ratings.count()
        if (counts < 2).any():
            raise ValueError(f"Each {system} question needs at least two ratings for sample SD.")
        if not (ratings.isna() | ratings.ge(1) & ratings.le(7)).all().all():
            raise ValueError(f"{system} contains ratings outside the expected 1-7 scale.")

        results[system] = pd.DataFrame({
            "mean": ratings.mean(),
            "std": ratings.std(ddof=1),
            "n": counts,
        })
    return results


def make_plot(results, output):
    """Create grouped vertical bars with symmetric one-SD error bars."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 24,
        "axes.labelsize": 27,
        "xtick.labelsize": 24,
        "ytick.labelsize": 24,
        "legend.fontsize": 25,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.12, top=0.81)
    x = np.arange(len(CATEGORIES))
    width = 0.34
    bars = []

    for i, (system, color) in enumerate(SYSTEM_COLORS.items()):
        stats = results[system]
        bars.append(ax.bar(
            x + (i - 0.5) * (width + 0.04),
            stats["mean"].to_numpy(),
            width=width,
            yerr=stats["std"].to_numpy(),
            color=color,
            label=system,
            capsize=7,
            error_kw={"ecolor": "black", "elinewidth": 1.8, "capthick": 1.8},
        ))

    fig.suptitle("Post-Questionnaire Ratings", fontsize=34, y=0.98)
    # Anchor the legend to the axes so it stays close to the graph.
    ax.legend(
        handles=bars, labels=list(SYSTEM_COLORS),
        loc="lower center", bbox_to_anchor=(0.5, 1.015),
        ncol=2, frameon=False, borderaxespad=0,
    )
    ax.set_xticks(x, CATEGORIES)
    ax.set_ylabel("Mean rating (7-point Likert)", labelpad=12)

    # Use a zero baseline for bar lengths, and show all error bars without
    # clipping. Mean + SD may exceed 7 even though individual ratings cannot.
    max_endpoint = max((stats["mean"] + stats["std"]).max() for stats in results.values())
    ax.set_ylim(0, max(7.5, float(max_endpoint) + 0.35))
    ax.set_yticks(np.arange(0, 8))
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#E5E5E5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=12)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "workbook", type=Path, nargs="?",
        default=Path("results/User Study (Responses).xlsx"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("plots/stats.pdf"),
        help="Output image path (PNG, SVG, or PDF, selected by extension).",
    )
    args = parser.parse_args()
    results = read_ratings(args.workbook)
    make_plot(results, args.output)
    print(pd.concat(results, names=["System", "Category"]).to_string(float_format="{:.3f}".format))
    print(f"\nSaved chart to {args.output.resolve()}")


if __name__ == "__main__":
    main()
