import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
output_dir = os.path.join(BASE_DIR, "outputs")
xai_dir    = os.path.join(output_dir, "xai")
os.makedirs(output_dir, exist_ok=True)

INCLUDE_HEADINGS = False

plt.rcParams.update({
    'font.sans-serif': 'DejaVu Sans',
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'pdf.fonttype': 42,
    'ps.fonttype': 42
})

BLUE_COLOR = '#3366CC'
ORANGE_COLOR = '#DC5812'
RED_COLOR = '#C8382B'
GREEN_COLOR = '#2D7D2D'
PURPLE_COLOR = '#6A1B9A'
TEAL_COLOR = '#00838F'
LIGHT_ORANGE = '#FF9233'
COLOR_CYCLE = [BLUE_COLOR, GREEN_COLOR, ORANGE_COLOR, PURPLE_COLOR, RED_COLOR, TEAL_COLOR, LIGHT_ORANGE]


def generate_r2_comparison_pdf():
    """Generate ML R² comparison figure from metrics."""
    metrics_path = os.path.join(output_dir, "ml_metrics.json")
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(f"{metrics_path} not found — run train_ml.py first.")

    with open(metrics_path) as f:
        metrics = json.load(f)

    df_r = pd.DataFrame(metrics).sort_values('R2', ascending=False).reset_index(drop=True)
    models = df_r['model'].tolist()
    r2_log_values = df_r['R2_log'].tolist()
    r2_orig_values = df_r['R2'].tolist()
    colors = (COLOR_CYCLE * (len(models) // len(COLOR_CYCLE) + 1))[:len(models)]

    pdf_path = os.path.join(output_dir, "ML_R2_Comparison_Publication.pdf")
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), dpi=300)

    if INCLUDE_HEADINGS:
        fig.suptitle("Vellore Crop Yield — Model Performance", fontsize=14, fontweight='bold', y=0.98)

    for ax, values, title in zip(axes, [r2_log_values, r2_orig_values],
                                  [r'$R^2$ Log Scale', r'$R^2$ Original Scale']):
        bars = ax.bar(models, values, color=colors, width=0.75)
        ax.set_ylabel(r'$R^2$', fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.set_xticklabels(models, rotation=30, ha='right')
        ax.axhline(y=0.9, color='#E91E63', linestyle='--', linewidth=1, label='0.9 threshold')
        ax.legend(loc='upper right', framealpha=0.9)
        if INCLUDE_HEADINGS:
            ax.set_title(title, fontsize=12)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2.0, bar.get_height() + 0.012, f'{v:.4f}',
                    ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(pdf_path, format='pdf', dpi=600, bbox_inches='tight')
    plt.close()
    print(f"ML R2 Comparison PDF: {pdf_path}")
    return df_r


def generate_decade_shap_pdf(model_name='xgboost'):
    """Generate 3-decade SHAP climate analysis figure."""
    csv_path = os.path.join(xai_dir, f"shap_decade_climate_{model_name}.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{csv_path} not found — run xai_explainer.py first.")

    dec_df = pd.read_csv(csv_path, index_col=0)
    features = dec_df.index.tolist()
    decade_cols = dec_df.columns.tolist()

    x = np.arange(len(features))
    width = 0.8 / len(decade_cols)
    d_colors = [BLUE_COLOR, ORANGE_COLOR, RED_COLOR]

    pdf_path = os.path.join(output_dir, f"Decade_Wise_SHAP_Climate_{model_name.capitalize()}.pdf")
    fig, ax = plt.subplots(figsize=(15, 5.5), dpi=300)

    for i, dec in enumerate(decade_cols):
        offset = (i - (len(decade_cols)-1)/2) * width
        ax.bar(x + offset, dec_df[dec].values, width, label=dec,
               color=d_colors[i % len(d_colors)])

    ax.set_ylabel('Mean |SHAP value| (log yield scale)', fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(features, rotation=35, ha='right', fontsize=9)
    ax.legend(loc='upper right', framealpha=0.95)
    ax.grid(True, linestyle='-', alpha=0.3, axis='y')
    ax.set_axisbelow(True)

    if INCLUDE_HEADINGS:
        plt.title(f"Climate Feature Impact on Yield — 3-Decade SHAP Analysis\n"
                  f"Vellore District (1997-2022) — {model_name}",
                  fontsize=12, fontweight='bold', pad=12)

    plt.tight_layout()
    plt.savefig(pdf_path, format='pdf', dpi=600, bbox_inches='tight')
    plt.close()
    print(f"Decade SHAP PDF: {pdf_path}")


if __name__ == "__main__":
    generate_r2_comparison_pdf()
    try:
        generate_decade_shap_pdf('xgboost')
    except FileNotFoundError as e:
        print(f"[SKIP] {e}")
