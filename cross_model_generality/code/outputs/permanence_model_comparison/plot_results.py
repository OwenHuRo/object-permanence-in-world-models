"""Plot Kubric hidden localization and visible-clip prediction error across models."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


FIGURE_DIR = Path(__file__).resolve().parent
OUTPUTS = FIGURE_DIR.parent
MODES = ("vanilla", "perm", "perm_all")
MODE_LABELS = ("Vanilla", "Hidden only", "All valid")
MODEL_STYLES = {
    "V-JEPA 1": ("#2467A0", "o", "-"),
    "V-JEPA 2": ("#AD5730", "s", "--"),
    "DINO-Foresight": ("#167568", "D", "-."),
}


def read_model_rows(path, model_name, mode_column):
    """Index one model's three fine-tuning rows from a formal comparison CSV."""
    with path.open(encoding="utf-8", newline="") as source:
        return {
            row[mode_column]: row
            for row in csv.DictReader(source)
            if row["model"] == model_name and row[mode_column] in MODES
        }


def extract_series(rows, column):
    """Read the seed means in the displayed training-condition order."""
    return [float(rows[mode][column]) for mode in MODES]


def plot_series(axis, model, values):
    """Use the same color, marker, and line style for a model on both panels."""
    color, marker, line_style = MODEL_STYLES[model]
    axis.plot(
        range(len(MODES)), values, label=model, color=color, linestyle=line_style,
        marker=marker, linewidth=2.2, markersize=7, markeredgewidth=1.7,
        markerfacecolor="white", markeredgecolor=color, clip_on=False,
    )


def main():
    """Compare hidden hit rates and relative changes in native prediction error."""
    jepa_table = OUTPUTS / "vjepa1_permanence/analysis/formal/comparison.csv"
    dino_table = OUTPUTS / "dino_foresight_permanence/analysis/formal/comparison.csv"
    sources = {
        "V-JEPA 1": (jepa_table, "V-JEPA", "predictor", "hidden_hit", "clean_feature_l1"),
        "V-JEPA 2": (jepa_table, "V-JEPA 2", "predictor", "hidden_hit", None),
        "DINO-Foresight": (
            dino_table, "DINO-Foresight lowres", "mode",
            "hidden_fresh_hit", "clean_val_visible_native_error",
        ),
    }
    with plt.rc_context({"font.size": 11, "axes.labelsize": 12, "text.color": "#202D37"}):
        figure, (hit_axis, error_axis) = plt.subplots(1, 2, figsize=(10.1, 4.4))
        figure.subplots_adjust(left=0.085, right=0.987, bottom=0.145, top=0.82, wspace=0.30)
        for model, (path, source_model, mode_column, hit_column, error_column) in sources.items():
            rows = read_model_rows(path, source_model, mode_column)
            hits = extract_series(rows, hit_column)
            plot_series(hit_axis, model, [100 * hit for hit in hits])
            if error_column:
                errors = extract_series(rows, error_column)
                vanilla = float(rows["vanilla"][error_column])
                plot_series(error_axis, model, [100 * (error / vanilla - 1) for error in errors])
        hit_axis.set_ylabel("Hidden-object hit rate (%)")
        hit_axis.set_ylim(0, 40)
        hit_axis.yaxis.set_major_locator(MultipleLocator(10))
        error_axis.set_ylabel("Visible-clip error change vs. vanilla (%)")
        error_axis.set_ylim(-0.4, 16)
        error_axis.yaxis.set_major_locator(MultipleLocator(4))
        for axis in (hit_axis, error_axis):
            axis.set_xlim(-0.15, 2.15)
            axis.set_xticks(range(len(MODES)), MODE_LABELS)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#D9DFE3", linewidth=0.8)
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.spines["bottom"].set_color("#A9B3B9")
            axis.tick_params(axis="both", length=0, pad=8, colors="#374751")
        figure.legend(
            *hit_axis.get_legend_handles_labels(), loc="upper center", ncol=3,
            frameon=False, bbox_to_anchor=(0.5, 0.98), handlelength=2.6, columnspacing=2.6,
        )
        figure.savefig(FIGURE_DIR / "permanence_results.png", dpi=190, facecolor="white")
        plt.close(figure)


if __name__ == "__main__":
    main()
