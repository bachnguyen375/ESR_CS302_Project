
"""
Generate a qualitative visual comparison for CS302 SPAN pruning.

Uses the selected image IDs:
    HR reference:       0000001
    Bicubic:            0000003
    Lanczos:            0000003
    Original SPAN:      0000003
    Pruned SPAN (24):   0000001
    Pruned SPAN (20):   0000001

Expected project structure:
    datasets/DIV2K_LSDIR_valid_HR/
    results/bicubic/
    results/lanczos/
    results/span/
    results/span_pruned_24/
    results/span_pruned/

Run from the project root:
    python post_training_structured_pruning/qualitative_comparison.py
"""

from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATASET = PROJECT_ROOT / "datasets" / "DIV2K_LSDIR_valid_HR"


# Each method has its own selected image ID.
METHODS = [
    ("HR reference", None, "0000001"),
    ("Bicubic", PROJECT_ROOT / "results" / "bicubic", "0000003"),
    ("Lanczos", PROJECT_ROOT / "results" / "lanczos", "0000003"),
    ("Original SPAN (28)", PROJECT_ROOT / "results" / "span", "0000003"),
    ("Pruned SPAN (24)", PROJECT_ROOT / "results" / "span_pruned_24", "0000001"),
    ("Pruned SPAN (20)", PROJECT_ROOT / "results" / "span_pruned", "0000001"),
]


# ============================================================
# IMAGE UTILITIES
# ============================================================

def find_image(folder: Path, image_id: str) -> Path:
    """
    Find an image by numeric filename stem,
    allowing common image extensions.
    """

    extensions = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]

    for ext in extensions:
        candidate = folder / f"{image_id}{ext}"

        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Could not find image {image_id} in:\n{folder}\n"
        "Check that the evaluation output exists and uses the expected filename."
    )


def load_rgb(path: Path) -> Image.Image:
    """Load an image and convert it to RGB."""
    return Image.open(path).convert("RGB")


def center_crop(
    image: Image.Image,
    crop_size: int,
    center_x=None,
    center_y=None
):
    """
    Crop a square region around the specified center.
    If no center is supplied, use the image center.
    """

    width, height = image.size

    cx = width // 2 if center_x is None else center_x
    cy = height // 2 if center_y is None else center_y

    # Prevent invalid crop sizes.
    crop_size = min(crop_size, width, height)

    half = crop_size // 2

    left = max(0, min(width - crop_size, cx - half))
    top = max(0, min(height - crop_size, cy - half))

    right = left + crop_size
    bottom = top + crop_size

    return image.crop((left, top, right, bottom)), (
        left, top, right, bottom
    )


# ============================================================
# MAIN
# ============================================================

def main():

      # Configuration
  
    crop_size = 256

    # Optional crop center in HR coordinates.
    # Leave as None to use the center of the HR image.
    crop_x = None
    crop_y = None

      # Load HR reference
  
    hr_path = find_image(DEFAULT_DATASET, "0000001")
    hr = load_rgb(hr_path)

    print("\nLoading selected images...")
    print(f"HR reference: {hr_path.name}")

      # Load all six selected images
  
    images = []

    for label, folder, image_id in METHODS:

        if folder is None:
            image = hr.copy()
            image_path = hr_path

        else:
            image_path = find_image(folder, image_id)
            image = load_rgb(image_path)

        print(f"{label}: {image_path.name}")

        # Resize only for display if dimensions differ.
        if image.size != hr.size:

            print(
                f"WARNING: {label} has size {image.size}, "
                f"while HR has size {hr.size}."
            )

            print("Resizing this image to HR dimensions for display.")

            image = image.resize(
                hr.size,
                Image.Resampling.BICUBIC
            )

        images.append((label, image))

      # Generate the same-coordinate detail crop
  
    _, crop_box = center_crop(
        hr,
        crop_size,
        crop_x,
        crop_y
    )

    left, top, right, bottom = crop_box

    print(f"\nHR image dimensions: {hr.size}")
    print(f"Detail crop coordinates: {crop_box}")

      # Mark crop region on each full image
  
    marked_images = []

    for label, image in images:

        marked = image.copy()

        draw = ImageDraw.Draw(marked)

        draw.rectangle(
            crop_box,
            outline=(30, 115, 190),
            width=max(3, hr.width // 500)
        )

        marked_images.append((label, marked))

      # Create two-row comparison figure
  
    fig, axes = plt.subplots(
        2,
        6,
        figsize=(21, 8.5),
        facecolor="white"
    )

    fig.suptitle(
        "QUALITATIVE COMPARISON — SELECTED OUTPUTS",
        fontsize=21,
        fontweight="bold",
        y=0.98,
        color="#171717"
    )

      # Display full images and detail crops
  
    for col, ((label, full_image), (_, original_image)) in enumerate(
        zip(marked_images, images)
    ):

        # First row: full images
        axes[0, col].imshow(full_image)

        axes[0, col].set_title(
            label,
            fontsize=11,
            fontweight="bold",
            pad=9
        )

        axes[0, col].axis("off")

        # Second row: detail crops
        crop = original_image.crop(crop_box)

        axes[1, col].imshow(crop)
        axes[1, col].axis("off")

    # Row labels
    axes[0, 0].set_ylabel(
        "Full image",
        fontsize=12,
        fontweight="bold"
    )

    axes[1, 0].set_ylabel(
        "Detail crop",
        fontsize=12,
        fontweight="bold"
    )

      # Footer
  
    fig.text(
        0.5,
        0.025,
        (
            "Selected outputs: image 0000001 and image 0000003. "
            "The same crop coordinates are displayed for all panels."
        ),
        ha="center",
        fontsize=10,
        color="#626B75"
    )

      # Figure layout
  
    plt.subplots_adjust(
        left=0.035,
        right=0.99,
        top=0.88,
        bottom=0.08,
        wspace=0.04,
        hspace=0.13
    )

      # Save output
  
    output_dir = PROJECT_ROOT / "pruning_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / "qualitative_comparison_selected_images.png"
    )

    fig.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("\n" + "=" * 55)
    print("QUALITATIVE COMPARISON GENERATED SUCCESSFULLY")
    print("=" * 55)

    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
