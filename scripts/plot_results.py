import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
BASE = Path(__file__).resolve().parents[1]

RESULTS_DIR = BASE / "paper_results"
CSV_PATH = RESULTS_DIR / "all_experiment_results.csv"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)
df["Experiment"] = df["Experiment"].astype(str)

# Consistent publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 600,
    "figure.dpi": 130,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {
    "random": "#9CA3AF",
    "fine_tuned": "#D97757",
    "frozen": "#5790C1",
    "adapter": "#8B79B7",
    "biological": "#258A77",
    "genept": "#C18A42",
}

def get_row(experiment):
    rows = df.loc[df["Experiment"] == experiment]
    if len(rows) != 1:
        raise ValueError(
            f"Expected one row for {experiment}, found {len(rows)}"
        )
    return rows.iloc[0]

def save_figure(fig, filename):
    for ext in ["png", "pdf", "svg"]:
        path = FIG_DIR / f"{filename}.{ext}"
        fig.savefig(
            path,
            dpi=600,
            bbox_inches="tight",
            facecolor="white"
        )
        print("Saved:", path)

# ============================================================
# FIGURE 2: MAIN CLIP CONFIGURATION COMPARISON
# ============================================================

# All these experiments use the original 21,448-pair test set.
experiments = [
    ("Random\nbaseline", "02_Random_Baseline", "random"),
    ("Contrastive\nfine-tuning", "01_Contrastive_FineTuning",
     "fine_tuned"),
    ("Frozen\nCLIP", "03_Pretrained_CLIP", "frozen"),
    ("Residual\nadapter (E2)", "06_Residual_Adapter_Epoch2",
     "adapter"),
    ("Biological\nCLIP", "10_Biological_CLIP_Original",
     "biological"),
]

labels = [item[0] for item in experiments]
rows = [get_row(item[1]) for item in experiments]
colors = [COLORS[item[2]] for item in experiments]

assert all(int(row["Test N"]) == 21448 for row in rows)

fig, ax = plt.subplots(figsize=(9, 4.8))

x = np.arange(len(labels))
width = 0.34

auprc = [row["Test AUPRC"] for row in rows]
auroc = [row["Test AUROC"] for row in rows]

bars1 = ax.bar(
    x - width / 2, auprc, width,
    label="AUPRC",
    color=colors,
    edgecolor="black",
    linewidth=0.4
)

bars2 = ax.bar(
    x + width / 2, auroc, width,
    label="AUROC",
    color=colors,
    alpha=0.48,
    edgecolor="black",
    linewidth=0.4,
    hatch="//"
)

for bars in [bars1, bars2]:
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.012,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=8
        )

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Predictive performance")
ax.set_ylim(0, 0.95)
ax.legend(frameon=False, loc="upper left")
ax.grid(axis="y", alpha=0.15)
ax.set_axisbelow(True)

fig.tight_layout()
save_figure(fig, "Figure2_CLIP_Configurations")
plt.show()
plt.close(fig)

# ============================================================
# FIGURE 3: RESIDUAL ADAPTER CHECKPOINT ANALYSIS
# ============================================================

adapter_experiments = [
    "05_Residual_Adapter_Epoch1_30",
    "06_Residual_Adapter_Epoch2",
    "07_Residual_Adapter_Epoch3",
    "08_Residual_Adapter_Epoch4",
    "09_Residual_Adapter_Epoch5",
]

adapter_rows = [get_row(name) for name in adapter_experiments]
epochs = np.arange(1, 6)

adapter_auprc = [r["Test AUPRC"] for r in adapter_rows]
adapter_auroc = [r["Test AUROC"] for r in adapter_rows]
adapter_f1 = [r["Test F1"] for r in adapter_rows]

frozen_auprc = get_row(
    "03_Pretrained_CLIP"
)["Test AUPRC"]

fig, ax = plt.subplots(figsize=(7.5, 4.8))

ax.plot(
    epochs, adapter_auprc,
    marker="o", linewidth=2.2,
    color=COLORS["biological"],
    label="AUPRC"
)

ax.plot(
    epochs, adapter_auroc,
    marker="s", linewidth=2,
    color=COLORS["frozen"],
    label="AUROC"
)

ax.plot(
    epochs, adapter_f1,
    marker="^", linewidth=2,
    color=COLORS["adapter"],
    label="F1-score"
)

ax.axhline(
    frozen_auprc,
    color=COLORS["fine_tuned"],
    linestyle="--",
    linewidth=1.5,
    label=f"Frozen CLIP AUPRC ({frozen_auprc:.3f})"
)

for epoch, value in zip(epochs, adapter_auprc):
    ax.annotate(
        f"{value:.3f}",
        (epoch, value),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        fontsize=8
    )

ax.set_xlabel("Residual adapter training epoch")
ax.set_ylabel("Test performance")
ax.set_xticks(epochs)
ax.set_ylim(0.50, 0.84)
ax.grid(alpha=0.15)
ax.legend(frameon=False, loc="lower left")
ax.set_axisbelow(True)

fig.tight_layout()
save_figure(fig, "Figure3_Residual_Adapter")
plt.show()
plt.close(fig)

# ============================================================
# FIGURE 4: FINAL GENEEM-CLIP VS GENEPT
# ============================================================

# Final controlled comparison:
# same 21,031-pair test set, 3 seeds per method.

clip_names = [
    "Final_Biological_CLIP_Seed42",
    "Final_Biological_CLIP_Seed123",
    "Final_Biological_CLIP_Seed2026",
]

genept_names = [
    "Final_GenePT_Seed42",
    "Final_GenePT_Seed123",
    "Final_GenePT_Seed2026",
]

clip_df = df[df["Experiment"].isin(clip_names)].copy()
genept_df = df[df["Experiment"].isin(genept_names)].copy()

assert len(clip_df) == 3
assert len(genept_df) == 3
assert (clip_df["Test N"] == 21031).all()
assert (genept_df["Test N"] == 21031).all()

metrics = [
    "Test AUPRC",
    "Test AUROC",
    "Test Accuracy",
    "Test F1"
]

metric_labels = [
    "AUPRC", "AUROC", "Accuracy", "F1-score"
]

clip_means = clip_df[metrics].mean().to_numpy()
clip_stds = clip_df[metrics].std(ddof=1).to_numpy()

genept_means = genept_df[metrics].mean().to_numpy()
genept_stds = genept_df[metrics].std(ddof=1).to_numpy()

fig, ax = plt.subplots(figsize=(8.5, 4.8))

x = np.arange(len(metrics))
width = 0.34

bars_clip = ax.bar(
    x - width / 2,
    clip_means,
    width,
    yerr=clip_stds,
    capsize=4,
    color=COLORS["biological"],
    label="GeneEm-CLIP",
    edgecolor="black",
    linewidth=0.4
)

bars_genept = ax.bar(
    x + width / 2,
    genept_means,
    width,
    yerr=genept_stds,
    capsize=4,
    color=COLORS["genept"],
    label="GenePT",
    edgecolor="black",
    linewidth=0.4
)

for bars, means, stds in [
    (bars_clip, clip_means, clip_stds),
    (bars_genept, genept_means, genept_stds)
]:
    for bar, mean, std in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean + std + 0.015,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=8
        )

ax.set_xticks(x)
ax.set_xticklabels(metric_labels)
ax.set_ylabel("Test performance (mean ± SD)")
ax.set_ylim(0, 0.95)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.15)
ax.set_axisbelow(True)

fig.tight_layout()
save_figure(fig, "Figure4_Final_Comparison")
plt.show()
plt.close(fig)

print("\nAll figures generated successfully.")
print("Output directory:", FIG_DIR)