
"""
Generate the Limitations & Future Work visual for the CS302 SPAN project.

Output:
    pruning_analysis/limitations_and_future_plan.png

Run from the project root:
    python post_training_structured_pruning/draw_pruning_limitations.py
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


#  
# PROJECT PATHS
#  

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "pruning_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "limitations_and_future_plan.png"


#  
# FIGURE CONFIGURATION
#  

fig, ax = plt.subplots(figsize=(16, 9))

fig.patch.set_facecolor("white")
ax.set_facecolor("white")

ax.set_xlim(0, 16)
ax.set_ylim(0, 9)
ax.axis("off")


#  
# HELPER FUNCTION: DRAW A ROUNDED BOX
#  

def draw_box(x, y, width, height, facecolor, edgecolor="#333333",
             linewidth=1.3, radius=0.15):

    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.04,rounding_size={radius}",
        linewidth=linewidth,
        edgecolor=edgecolor,
        facecolor=facecolor
    )

    ax.add_patch(box)


#  
# TITLE
#  

ax.text(
    8,
    8.55,
    "LIMITATIONS & FUTURE WORK",
    ha="center",
    va="center",
    fontsize=24,
    fontweight="bold",
    color="#171717"
)

ax.text(
    8,
    8.15,
    "Current challenges and directions for improving structured channel pruning",
    ha="center",
    va="center",
    fontsize=12,
    color="#626B75"
)


#  
# COLUMN HEADERS
#  

# Left column: Limitations
draw_box(
    0.55, 7.35, 7.1, 0.55,
    facecolor="#FCEEEE",
    edgecolor="#B85C5C"
)

ax.text(
    4.1, 7.625,
    "LIMITATIONS",
    ha="center",
    va="center",
    fontsize=17,
    fontweight="bold",
    color="#963C3C"
)


# Right column: Future work
draw_box(
    8.35, 7.35, 7.1, 0.55,
    facecolor="#EAF3FC",
    edgecolor="#5B88B5"
)

ax.text(
    11.9, 7.625,
    "FUTURE WORK",
    ha="center",
    va="center",
    fontsize=17,
    fontweight="bold",
    color="#245B91"
)


#  
# LEFT COLUMN: LIMITATIONS
#  

limitations = [
    {
        "y": 5.65,
        "number": "01",
        "title": "Reconstruction quality degradation",
        "lines": [
            "24 channels: PSNR drops from 25.03 to 17.89 dB.",
            "20 channels: PSNR drops to 7.99 dB.",
            "Parameter reduction comes at a substantial",
            "reconstruction quality cost."
        ]
    },
    {
        "y": 3.85,
        "number": "02",
        "title": "Limited channel-importance estimation",
        "lines": [
            "Uses accumulated L1 weight magnitudes.",
            "Weight magnitude may not reflect the actual",
            "contribution of each channel to image reconstruction."
        ]
    },
    {
        "y": 2.05,
        "number": "03",
        "title": "No post-pruning fine-tuning",
        "lines": [
            "The pruned models are evaluated immediately",
            "after channel removal.",
            "Remaining weights are not fine-tuned to recover quality."
        ]
    }
]

for item in limitations:

    x = 0.55
    y = item["y"]
    width = 7.1
    height = 1.55

    draw_box(
        x, y, width, height,
        facecolor="#FFF9F9",
        edgecolor="#D9A5A5"
    )

    # Number
    ax.text(
        x + 0.35,
        y + 1.17,
        item["number"],
        ha="left",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#B85C5C"
    )

    # Heading
    ax.text(
        x + 0.9,
        y + 1.17,
        item["title"],
        ha="left",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#333333"
    )

    # Description
    ax.text(
        x + 0.9,
        y + 0.78,
        "\n".join(item["lines"]),
        ha="left",
        va="top",
        fontsize=10.2,
        color="#555555",
        linespacing=1.35
    )


#  
# RIGHT COLUMN: FUTURE WORK
#  

future_work = [
    {
        "y": 5.65,
        "number": "01",
        "title": "Improve channel-importance estimation",
        "lines": [
            "Explore activation-based and reconstruction-aware",
            "importance metrics.",
            "Evaluate each channel's impact on output quality."
        ]
    },
    {
        "y": 3.85,
        "number": "02",
        "title": "Fine-tune pruned models",
        "lines": [
            "Fine-tune the remaining network weights after pruning.",
            "Aim to recover reconstruction quality while",
            "retaining a smaller architecture."
        ]
    },
    {
        "y": 2.05,
        "number": "03",
        "title": "Explore different pruning ratios",
        "lines": [
            "Evaluate more channel configurations.",
            "Identify a better trade-off between model size",
            "and reconstruction quality."
        ]
    },
    {
        "y": 0.35,
        "number": "04",
        "title": "Expand efficiency evaluation",
        "lines": [
            "Measure FLOPs and actual model size.",
            "Repeat inference-time measurements under",
            "consistent hardware conditions."
        ]
    }
]

for item in future_work:

    x = 8.35
    y = item["y"]
    width = 7.1
    height = 1.55

    draw_box(
        x, y, width, height,
        facecolor="#F7FAFE",
        edgecolor="#A5C2DF"
    )

    # Number
    ax.text(
        x + 0.35,
        y + 1.17,
        item["number"],
        ha="left",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#4C80B5"
    )

    # Heading
    ax.text(
        x + 0.9,
        y + 1.17,
        item["title"],
        ha="left",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#333333"
    )

    # Description
    ax.text(
        x + 0.9,
        y + 0.78,
        "\n".join(item["lines"]),
        ha="left",
        va="top",
        fontsize=10.2,
        color="#555555",
        linespacing=1.35
    )


#  
# BOTTOM TAKEAWAY
#  

draw_box(
    2.0, -0.05, 12.0, 0.0,
    facecolor="white",
    edgecolor="white",
    linewidth=0
)


#  
# SAVE FIGURE
#  

plt.subplots_adjust(
    left=0.025,
    right=0.975,
    top=0.97,
    bottom=0.035
)

fig.savefig(
    OUTPUT_PATH,
    dpi=250,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print("=" * 60)
print("LIMITATIONS & FUTURE WORK FIGURE GENERATED")
print("=" * 60)
print(f"Output: {OUTPUT_PATH}")
