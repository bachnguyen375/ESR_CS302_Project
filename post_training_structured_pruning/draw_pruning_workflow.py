
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ==========================================
# POST-TRAINING STRUCTURED PRUNING WORKFLOW
# ==========================================

fig, ax = plt.subplots(figsize=(16, 9))

fig.patch.set_facecolor("white")
ax.set_facecolor("white")

ax.set_xlim(0, 16)
ax.set_ylim(0, 9)
ax.axis("off")

# Colors
BLUE = "#2876B9"
LIGHT_BLUE = "#EAF3FA"
DARK = "#222222"
GREY = "#666666"
LIGHT_GREY = "#F5F5F5"

 # Title
 
ax.text(
    8, 8.35,
    "POST-TRAINING STRUCTURED PRUNING",
    fontsize=25,
    fontweight="bold",
    ha="center",
    color="black"
)

ax.text(
    8, 7.85,
    "SPAN Channel Pruning Workflow",
    fontsize=15,
    ha="center",
    color=GREY
)

 # Helper: Draw process box
 
def draw_box(x, y, width, height, title, description,
             number=None, highlight=False):

    face = LIGHT_BLUE if highlight else "white"
    edge = BLUE if highlight else DARK

    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.04",
        linewidth=1.5,
        edgecolor=edge,
        facecolor=face
    )

    ax.add_patch(box)

    if number is not None:
        ax.text(
            x + 0.25,
            y + height - 0.35,
            str(number),
            fontsize=13,
            fontweight="bold",
            color=BLUE,
            ha="center",
            va="center"
        )

    ax.text(
        x + width / 2,
        y + height * 0.63,
        title,
        fontsize=13,
        fontweight="bold",
        ha="center",
        va="center",
        color=DARK
    )

    ax.text(
        x + width / 2,
        y + height * 0.29,
        description,
        fontsize=10,
        ha="center",
        va="center",
        color=GREY,
        linespacing=1.4
    )


 # Helper: Draw arrows
 
def draw_arrow(x1, y1, x2, y2):

    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=18,
        linewidth=1.6,
        color=DARK
    )

    ax.add_patch(arrow)


 # Main workflow
 
box_y = 4.65
box_width = 2.35
box_height = 1.65

positions = [0.35, 3.05, 5.75, 8.45, 11.15, 13.85]

stages = [
    (
        "Pretrained SPAN",
        "Original model\n28 channels"
    ),
    (
        "Importance Estimation",
        "Calculate L1 weight\nmagnitudes"
    ),
    (
        "Channel Ranking",
        "Rank channels by\nimportance"
    ),
    (
        "Top-K Selection",
        "Retain 24 or 20\nchannels"
    ),
    (
        "Model Reconstruction",
        "Slice weights and\nrebuild SPAN"
    ),
    (
        "Evaluation",
        "PSNR, SSIM, size\nand inference time"
    )
]

for i, (x, stage) in enumerate(zip(positions, stages)):

    draw_box(
        x, box_y,
        box_width, box_height,
        stage[0], stage[1],
        number=i + 1,
        highlight=(i == 5)
    )

    if i < len(positions) - 1:
        draw_arrow(
            x + box_width + 0.05,
            box_y + box_height / 2,
            positions[i + 1] - 0.08,
            box_y + box_height / 2
        )


 # Pruning configurations
 
ax.text(
    8, 3.65,
    "PRUNING CONFIGURATIONS",
    fontsize=17,
    fontweight="bold",
    ha="center",
    color=DARK
)

# Original model
draw_box(
    2.0, 1.55, 3.3, 1.35,
    "Original SPAN",
    "28 feature channels\n150,688 parameters"
)

# 24 channels
draw_box(
    6.35, 1.55, 3.3, 1.35,
    "Pruned SPAN",
    "24 channels\n112,368 parameters",
    highlight=True
)

# 20 channels
draw_box(
    10.7, 1.55, 3.3, 1.35,
    "Pruned SPAN",
    "20 channels\n79,648 parameters",
    highlight=True
)

 # Footer
 
ax.text(
    8, 0.75,
    "Post-training pruning without fine-tuning",
    fontsize=13,
    ha="center",
    color=BLUE,
    fontweight="bold"
)

 # Save
 
plt.savefig(
    "pruning_workflow.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()

print("Saved: pruning_workflow.png")
