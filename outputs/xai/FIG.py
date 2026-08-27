"""
plot_shap_stability.py

Generates a conference-quality PDF figure of SHAP feature-ranking stability
(Spearman rho, untuned vs. tuned models) under Bayesian hyperparameter
optimization, with 95% bootstrap confidence intervals.

All plotted values (model order, rho, CI bounds) are read directly from
'explanation_stability_hpo.csv' -- nothing is hardcoded.

Usage:
    python plot_shap_stability.py --csv explanation_stability_hpo.csv \
                                   --out explanation_stability_hpo.pdf
"""

import argparse
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--csv", default="explanation_stability_hpo.csv",
        help="Path to input CSV (must contain columns: model, spearman_rho, "
             "rho_ci_low, rho_ci_high).",
    )
    p.add_argument(
        "--out", default="explanation_stability_hpo.pdf",
        help="Output PDF path.",
    )
    p.add_argument(
        "--ref-line", type=float, default=0.70,
        help="Reference Spearman rho threshold to draw as a dashed line "
             "(default: 0.70, a commonly-cited 'strong agreement' cutoff).",
    )
    p.add_argument(
        "--sort", choices=["none", "desc", "asc"], default="none",
        help="Optionally sort bars by spearman_rho. Default keeps CSV row order.",
    )
    return p


def set_publication_style():
    """Matplotlib rcParams tuned for two-column conference figures."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Nimbus Roman"],
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 9.5,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "black",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,   # embed TrueType (editable text in Illustrator/Acrobat)
        "ps.fonttype": 42,
    })


def main():
    args = build_parser().parse_args()
    set_publication_style()

    df = pd.read_csv(args.csv)

    required_cols = {"model", "spearman_rho", "rho_ci_low", "rho_ci_high"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required column(s): {missing}")

    if args.sort == "desc":
        df = df.sort_values("spearman_rho", ascending=False).reset_index(drop=True)
    elif args.sort == "asc":
        df = df.sort_values("spearman_rho", ascending=True).reset_index(drop=True)

    models = df["model"].tolist()
    rho = df["spearman_rho"].to_numpy()
    ci_low = df["rho_ci_low"].to_numpy()
    ci_high = df["rho_ci_high"].to_numpy()

    # Asymmetric error bars derived directly from the bootstrap CI bounds
    err_low = rho - ci_low
    err_high = ci_high - rho
    yerr = [err_low, err_high]

    x = range(len(models))
    bar_color = "#3268CC"

    fig, ax = plt.subplots(figsize=(7.0, 4.3), dpi=300)

    bars = ax.bar(
        x, rho,
        width=0.62,
        color=bar_color,
        edgecolor="black",
        linewidth=0.6,
        zorder=3,
        label="Spearman $\\rho$",
    )

    ax.errorbar(
        x, rho, yerr=yerr,
        fmt="none",
        ecolor="black",
        elinewidth=1.1,
        capsize=3.5,
        capthick=1.1,
        zorder=4,
        label="95% CI",
    )

    ax.axhline(
        args.ref_line,
        color="#2E6F40",
        linestyle="--",
        linewidth=1.3,
        zorder=2,
        label=f"$\\rho$ = {args.ref_line:.2f}",
    )

    ax.set_xticks(list(x))
    ax.set_xticklabels(models)
    ax.set_ylabel("Spearman $\\rho$")
    ax.set_ylim(0, 1.06)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax.legend(
        loc="lower right",
        frameon=True,
        framealpha=0.92,
        edgecolor="0.6",
        borderpad=0.4,
        fontsize=7.5,
        handlelength=1.4,
        handletextpad=0.5,
        labelspacing=0.3,
    )

    fig.tight_layout()
    fig.savefig(args.out, format="pdf", bbox_inches="tight")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()