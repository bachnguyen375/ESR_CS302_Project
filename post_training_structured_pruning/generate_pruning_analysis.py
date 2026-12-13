"""
CS302 - SPAN post-training structured pruning results
------------------------------------------------------
This script consolidates the metrics printed by evaluate_pruned.py and
the original SPAN baseline evaluation, calculates derived comparisons,
and generates:
  1. quantitative_results.csv
  2. quantitative_results.png
  3. parameter_reduction_vs_psnr.png
  4. key_takeaways.png
  5. pruning_results_summary.txt

IMPORTANT:
- The PSNR, SSIM, inference-time and parameter values below are the
  measured results from the evaluation runs.
- The script does NOT calculate PSNR/SSIM from the saved PNG outputs.
  Those metrics must come from the evaluation program.
- Runtime is a single reported CPU measurement per run; treat speed
  comparisons as indicative, not conclusive.
"""

from pathlib import Path
import csv
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. MEASURED RESULTS
# Update these values only if you rerun the evaluations.
# Inference time is seconds per image, as printed by evaluator.
# ------------------------------------------------------------

RESULTS = [
    {
        "model": "Original SPAN",
        "channels": 28,
        "parameters": 150688,
        "psnr_db": 25.0332,
        "ssim": 0.7608,
        "inference_seconds": 0.507113,
    },
    {
        "model": "Pruned SPAN",
        "channels": 24,
        "parameters": 112368,
        "psnr_db": 17.8881,
        "ssim": 0.3276,
        "inference_seconds": 0.409717,
    },
    {
        "model": "Pruned SPAN",
        "channels": 20,
        "parameters": 79648,
        "psnr_db": 7.9891,
        "ssim": 0.0120,
        "inference_seconds": 0.412043,
    },
]

# Evaluation protocol from the project
DATASET = "DIV2K_LSDIR_valid_HR"
NUM_IMAGES = 100
SCALE = 4
DOWNSAMPLING = "Bicubic"
DEVICE = "CPU"

# ------------------------------------------------------------
# 2. CALCULATE DERIVED RESULTS
# ------------------------------------------------------------

baseline = RESULTS[0]
for row in RESULTS:
    row["parameter_reduction_pct"] = (
        1 - row["parameters"] / baseline["parameters"]
    ) * 100
    row["inference_ms"] = row["inference_seconds"] * 1000
    row["speedup_vs_baseline"] = (
        baseline["inference_seconds"] / row["inference_seconds"]
    )
    row["psnr_change_db"] = row["psnr_db"] - baseline["psnr_db"]
    row["ssim_change"] = row["ssim"] - baseline["ssim"]

# ------------------------------------------------------------
# 3. OUTPUT DIRECTORY AND CSV
# ------------------------------------------------------------

OUTPUT_DIR = Path("pruning_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

csv_path = OUTPUT_DIR / "quantitative_results.csv"
fieldnames = [
    "model", "channels", "parameters", "parameter_reduction_pct",
    "psnr_db", "psnr_change_db", "ssim", "ssim_change",
    "inference_ms", "speedup_vs_baseline",
]
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in RESULTS:
        writer.writerow({key: row[key] for key in fieldnames})

# ------------------------------------------------------------
# 4. QUANTITATIVE RESULTS TABLE
# ------------------------------------------------------------

BLUE = "#2876B9"
PALE_BLUE = "#EAF3FA"
DARK = "#202020"
GREY = "#626B75"
GRID = "#C9D8E6"

fig, ax = plt.subplots(figsize=(14, 4.8))
fig.patch.set_facecolor("white")
ax.axis("off")
ax.set_title(
    "QUANTITATIVE RESULTS",
    fontsize=20, fontweight="bold", color=DARK, pad=20
)

headers = [
    "Model", "Channels", "Parameters", "Reduction",
    "PSNR (dB)", "SSIM", "Time (ms)"
]
table_data = []
for i, r in enumerate(RESULTS):
    reduction = "—" if i == 0 else f'{r["parameter_reduction_pct"]:.2f}%'
    table_data.append([
        r["model"], str(r["channels"]), f'{r["parameters"]:,}',
        reduction, f'{r["psnr_db"]:.4f}', f'{r["ssim"]:.4f}',
        f'{r["inference_ms"]:.1f}'
    ])

table = ax.table(
    cellText=table_data,
    colLabels=headers,
    cellLoc="center",
    colLoc="center",
    loc="center",
    colWidths=[0.18, 0.10, 0.15, 0.13, 0.13, 0.10, 0.11],
)
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.0)

for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor(GRID)
    cell.set_linewidth(0.8)
    if row == 0:
        cell.set_facecolor(BLUE)
        cell.get_text().set_color("white")
        cell.get_text().set_weight("bold")
    else:
        cell.set_facecolor(PALE_BLUE if row == 1 else "white")
        cell.get_text().set_color(DARK)
        if col == 0:
            cell.get_text().set_weight("bold")

fig.text(
    0.5, 0.04,
    f"{DATASET} | First {NUM_IMAGES} sorted images | x{SCALE} | "
    f"{DOWNSAMPLING} LR generation | {DEVICE}",
    ha="center", fontsize=9, color=GREY
)
fig.savefig(OUTPUT_DIR / "quantitative_results.png",
            dpi=250, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------
# 5. PARAMETER REDUCTION VS. PSNR
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8.5, 5.5))
fig.patch.set_facecolor("white")

x = [r["parameter_reduction_pct"] for r in RESULTS]
y = [r["psnr_db"] for r in RESULTS]
labels = [
    f'{r["channels"]} channels' for r in RESULTS
]

ax.plot(x, y, color=BLUE, linewidth=2, zorder=1)
ax.scatter(x, y, s=130, color=[DARK, "#6FA7D8", BLUE],
           edgecolor="white", linewidth=1.5, zorder=2)

for xi, yi, label in zip(x, y, labels):
    ax.annotate(
        label, (xi, yi), xytext=(8, 9),
        textcoords="offset points", fontsize=10, color=DARK
    )

ax.set_title("PARAMETER REDUCTION VS. PSNR",
             fontsize=17, fontweight="bold", color=DARK, pad=14)
ax.set_xlabel("Parameter reduction (%)", fontsize=11)
ax.set_ylabel("PSNR (dB)", fontsize=11)
ax.grid(True, linestyle="--", alpha=0.35, color=GRID)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_xlim(-4, max(x) + 9)
ax.set_ylim(0, max(y) + 5)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "parameter_reduction_vs_psnr.png",
            dpi=250, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------
# 6. KEY TAKEAWAYS GENERATED FROM THE DATA
# ------------------------------------------------------------

p24, p20 = RESULTS[1], RESULTS[2]
takeaways = [
    (
        f"Parameter count decreased by "
        f"{p24['parameter_reduction_pct']:.2f}% with 24 channels "
        f"and {p20['parameter_reduction_pct']:.2f}% with 20 channels."
    ),
    (
        f"Measured inference time was {p24['inference_ms']:.1f} ms "
        f"(24 channels) and {p20['inference_ms']:.1f} ms "
        f"(20 channels), compared with "
        f"{baseline['inference_ms']:.1f} ms for original SPAN. "
        "These are single-run CPU measurements."
    ),
    (
        f"Reconstruction quality decreased: PSNR changed by "
        f"{p24['psnr_change_db']:.4f} dB (24 channels) and "
        f"{p20['psnr_change_db']:.4f} dB (20 channels); "
        "fine-tuning was not performed."
    ),
    (
        f"SSIM changed by {p24['ssim_change']:.4f} (24 channels) "
        f"and {p20['ssim_change']:.4f} (20 channels), showing "
        "that the current pruning configuration did not preserve "
        "reconstruction quality."
    ),
]

fig, ax = plt.subplots(figsize=(13, 5.2))
fig.patch.set_facecolor("white")
ax.axis("off")
ax.set_title("KEY TAKEAWAYS", fontsize=20, fontweight="bold",
             color=BLUE, loc="left", pad=18)

y_positions = [0.78, 0.57, 0.34, 0.12]
for text, y_pos in zip(takeaways, y_positions):
    ax.text(0.02, y_pos, "•", transform=ax.transAxes,
            fontsize=22, color=BLUE, va="center")
    ax.text(0.07, y_pos, text, transform=ax.transAxes,
            fontsize=11.5, color=DARK, va="center", wrap=True)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "key_takeaways.png",
            dpi=250, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------
# 7. WRITE A TEXT SUMMARY AND PRINT THE CALCULATIONS
# ------------------------------------------------------------

summary_path = OUTPUT_DIR / "pruning_results_summary.txt"
with summary_path.open("w", encoding="utf-8") as f:
    f.write("SPAN POST-TRAINING STRUCTURED PRUNING RESULTS\n")
    f.write("=" * 52 + "\n\n")
    f.write(f"Dataset: {DATASET}\n")
    f.write(f"Images: first {NUM_IMAGES} sorted images\n")
    f.write(f"Scale: x{SCALE}\n")
    f.write(f"LR generation: {DOWNSAMPLING}\n")
    f.write(f"Device: {DEVICE}\n")
    f.write("Fine-tuning: Not performed\n\n")
    for r in RESULTS:
        f.write(f'{r["model"]} ({r["channels"]} channels)\n')
        f.write(f'  Parameters: {r["parameters"]:,}\n')
        f.write(f'  Parameter reduction: {r["parameter_reduction_pct"]:.2f}%\n')
        f.write(f'  PSNR: {r["psnr_db"]:.4f} dB\n')
        f.write(f'  SSIM: {r["ssim"]:.4f}\n')
        f.write(f'  Inference time: {r["inference_ms"]:.1f} ms/image\n\n')
    f.write("Interpretation:\n")
    f.write("- Parameter count decreased as channels were removed.\n")
    f.write("- PSNR and SSIM decreased substantially in these runs.\n")
    f.write("- Timing differences are based on single CPU runs and need repeated benchmarking.\n")
    f.write("- Fine-tuning may be investigated as future work; it was not part of these results.\n")

print("\nGenerated files:")
for filename in [
    "quantitative_results.csv",
    "quantitative_results.png",
    "parameter_reduction_vs_psnr.png",
    "key_takeaways.png",
    "pruning_results_summary.txt",
]:
    print(f"  {OUTPUT_DIR / filename}")

print("\nDerived comparison against original SPAN:")
for r in RESULTS[1:]:
    print(f'\n{r["channels"]} channels:')
    print(f'  Parameter reduction: {r["parameter_reduction_pct"]:.2f}%')
    print(f'  PSNR change: {r["psnr_change_db"]:.4f} dB')
    print(f'  SSIM change: {r["ssim_change"]:.4f}')
    print(f'  Inference time: {r["inference_ms"]:.1f} ms/image')
    print(f'  Measured speed ratio: {r["speedup_vs_baseline"]:.3f}x')

print("\nDone. Check the pruning_analysis/ folder.")
