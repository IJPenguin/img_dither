"""
Pixel-by-pixel dithering halftone effect.
Creates an image where each output pixel is either filled or empty based on
ordered dithering, producing a dot-density pattern that represents shading.

Uses Segment Anything Model (SAM) for subject extraction with mask refinement.
"""

import numpy as np
from PIL import Image, ImageDraw
import argparse
import os
import cv2
from scipy import ndimage

# SAM imports
try:
    import torch
    from segment_anything import sam_model_registry, SamPredictor, SamAutomaticMaskGenerator
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False

# Get the directory of this script for model path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SAM_CHECKPOINT = os.path.join(SCRIPT_DIR, "sam_vit_b.pth")
SAM_MODEL_TYPE = "vit_b"


# Configuration
CONFIG = {
    "background_color": (0xED, 0xC9, 0xAF),  # Light blue background 
    # "background_color": (0xAB, 0xC4, 0xFF),  # Light blue background 
    "dot_color": (0x00, 0x00, 0x00),  # Dark blue dots
    # "dot_color": (0x00, 0x12, 0x33),  # Dark blue dots
    "pixel_size": 3,  # Size of each output pixel (dot diameter)
    "background_dot_spacing": 25,  # Spacing between background dots (sparse pattern)
    "gamma": 1.0,  # Gamma correction
    "contrast": 2.5,  # Contrast enhancement factor
    "brightness": 0.0,  # Brightness adjustment (-1 to 1, 0 = auto-detect)
    "highlights": 1.0,  # Highlights boost (>1 = brighter highlights, fewer dots in light areas)
    "scale": 1.0,  # Output resolution scale factor
}


# 8x8 Bayer ordered dithering matrix (normalized to 0-1)
BAYER_MATRIX_8X8 = np.array([
    [ 0, 32,  8, 40,  2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44,  4, 36, 14, 46,  6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [ 3, 35, 11, 43,  1, 33,  9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47,  7, 39, 13, 45,  5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21]
], dtype=np.float32) / 64.0


def refine_mask(mask, iterations=3, keep_largest=True):
    """
    Refine the mask using morphological operations.
    - Close small holes
    - Smooth edges
    - Remove small artifacts
    - Optionally keep only the largest connected component
    """
    # Convert to uint8 if needed
    mask = mask.astype(np.uint8)
    
    # Close small holes (morphological closing)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    
    # Remove small noise (morphological opening)
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small, iterations=2)
    
    # Keep only the largest connected component
    if keep_largest:
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels > 1:
            # Find largest component (excluding background which is label 0)
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    
    # Smooth edges with Gaussian blur then threshold
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    
    # Fill holes using flood fill
    mask_filled = mask.copy()
    h, w = mask.shape[:2]
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(mask_filled, flood_mask, (0, 0), 255)
    mask_filled = cv2.bitwise_not(mask_filled)
    mask = cv2.bitwise_or(mask, mask_filled)
    
    # Final smoothing pass
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    
    return mask


def extract_subject_sam(image_path):
    """
    Extract the subject from an image using Segment Anything Model (SAM).
    Uses a bounding box prompt with point prompts for better person isolation.
    Returns the original image array, grayscale array, and refined alpha mask.
    """
    if not SAM_AVAILABLE:
        raise ImportError("SAM is not available. Install with: pip install segment-anything-py torch torchvision")
    
    if not os.path.exists(SAM_CHECKPOINT):
        raise FileNotFoundError(
            f"SAM checkpoint not found at {SAM_CHECKPOINT}. "
            "Download from: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
        )
    
    print("Loading SAM model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
    sam.to(device=device)
    
    # Load image
    original = Image.open(image_path).convert("RGB")
    image_np = np.array(original)
    h, w = image_np.shape[:2]
    
    print("Running SAM inference...")
    predictor = SamPredictor(sam)
    predictor.set_image(image_np)
    
    # Define a bounding box for the person (centered, covering most of image)
    # Format: [x_min, y_min, x_max, y_max]
    margin_x = int(w * 0.15)
    margin_y_top = int(h * 0.05)
    margin_y_bottom = int(h * 0.02)
    box = np.array([margin_x, margin_y_top, w - margin_x, h - margin_y_bottom])
    
    # Central foreground points
    points = np.array([
        [w // 2, int(h * 0.2)],   # Head area
        [w // 2, int(h * 0.4)],   # Upper body
        [w // 2, int(h * 0.6)],   # Mid body
    ])
    labels = np.array([1, 1, 1])  # All foreground
    
    # Predict with box + points
    masks, scores, logits = predictor.predict(
        point_coords=points,
        point_labels=labels,
        box=box,
        multimask_output=True,
    )
    
    # Select the mask with highest score
    best_mask_idx = np.argmax(scores)
    mask = masks[best_mask_idx]
    
    # Convert boolean mask to uint8
    alpha_mask = (mask * 255).astype(np.uint8)
    
    # Refine the mask
    print("Refining mask...")
    alpha_mask = refine_mask(alpha_mask, iterations=5, keep_largest=True)
    
    # Convert to grayscale for dithering
    grayscale = np.array(original.convert("L"))
    
    return image_np, grayscale, alpha_mask


def extract_subject(image_path):
    """
    Extract the subject from an image using SAM.
    Wrapper function for compatibility.
    """
    return extract_subject_sam(image_path)


def apply_ordered_dithering(grayscale, gamma=1.0, contrast=1.5, brightness=0.0, highlights=1.0):
    """
    Apply ordered dithering using Bayer matrix.
    Returns a binary array where True = draw dot, False = no dot.
    
    Args:
        grayscale: Input grayscale image
        gamma: Gamma correction (>1 = lighter output, <1 = darker)
        contrast: Contrast enhancement factor
        brightness: Brightness adjustment (-1 to 1, 0 = no change)
        highlights: Highlights boost (>1 = brighter highlights, fewer dots in light areas)
    """
    height, width = grayscale.shape
    
    # Normalize grayscale to 0-1
    normalized = grayscale.astype(np.float32) / 255.0
    
    # Auto-brightness: detect if image is dark and boost if needed
    mean_brightness = np.mean(normalized)
    if brightness == 0.0 and mean_brightness < 0.35:
        # Image is dark, auto-boost brightness
        brightness = 0.35 - mean_brightness
        print(f"  Auto-adjusting brightness by +{brightness:.2f} (image is dark)")
    
    # Apply brightness adjustment
    normalized = normalized + brightness
    normalized = np.clip(normalized, 0.0, 1.0)
    
    # Apply contrast enhancement (stretch around midpoint)
    midpoint = 0.5
    normalized = (normalized - midpoint) * contrast + midpoint
    normalized = np.clip(normalized, 0.0, 1.0)
    
    # Apply highlights boost - push light values even lighter
    # Using a power curve that affects bright areas more than dark areas
    if highlights != 1.0:
        # highlights > 1: boost light areas (fewer dots)
        # highlights < 1: reduce light areas (more dots)
        normalized = np.power(normalized, 1.0 / highlights)
        normalized = np.clip(normalized, 0.0, 1.0)
    
    # Apply gamma correction (invert because we want dark = more dots)
    # Higher values = darker = more dots
    darkness = 1.0 - normalized
    darkness = np.power(darkness, gamma)
    
    # Create threshold matrix by tiling the Bayer matrix
    threshold = np.tile(
        BAYER_MATRIX_8X8,
        (height // 8 + 1, width // 8 + 1)
    )[:height, :width]
    
    # Compare darkness to threshold: if darkness > threshold, draw a dot
    dots = darkness > threshold
    
    return dots


def create_dotted_background(width, height, pixel_size, dot_spacing, bg_color, dot_color, subject_mask=None):
    """
    Create a background with sparse, evenly-spaced dots.
    If subject_mask is provided, dots are only drawn outside the subject area.
    """
    # Create background
    background = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(background)
    
    # Calculate grid positions for sparse dots
    dot_radius = pixel_size // 2
    
    for y in range(0, height, dot_spacing):
        for x in range(0, width, dot_spacing):
            # If we have a subject mask, only draw dot if this position is outside the subject
            if subject_mask is not None:
                # Check if this position is inside the subject mask
                # Use a small sampling area around the dot position
                y_min = max(0, y - dot_radius)
                y_max = min(height, y + dot_radius + 1)
                x_min = max(0, x - dot_radius)
                x_max = min(width, x + dot_radius + 1)
                
                mask_region = subject_mask[y_min:y_max, x_min:x_max]
                if mask_region.size > 0 and np.mean(mask_region) > 64:
                    # This dot would be inside the subject area, skip it
                    continue
            
            # Draw a small dot
            x0 = x - dot_radius
            y0 = y - dot_radius
            x1 = x + dot_radius
            y1 = y + dot_radius
            draw.ellipse([x0, y0, x1, y1], fill=dot_color)
    
    return background


def build_dithered_subject(
    grayscale,
    alpha_mask,
    output_size,
    pixel_size,
    dot_color,
    gamma=1.0,
    contrast=1.5,
    brightness=0.0,
    highlights=1.0
):
    """
    Build the subject pixel by pixel using ordered dithering.
    Returns an RGBA image with the dithered subject.
    """
    orig_height, orig_width = grayscale.shape
    out_width, out_height = output_size
    
    # Calculate the grid dimensions
    grid_cols = out_width // pixel_size
    grid_rows = out_height // pixel_size
    
    # Resize grayscale and mask to match grid
    grayscale_resized = np.array(
        Image.fromarray(grayscale).resize((grid_cols, grid_rows), Image.Resampling.BILINEAR)
    )
    mask_resized = np.array(
        Image.fromarray(alpha_mask).resize((grid_cols, grid_rows), Image.Resampling.BILINEAR)
    )
    
    # Apply ordered dithering to get binary dot pattern
    dots = apply_ordered_dithering(grayscale_resized, gamma, contrast, brightness, highlights)
    
    # Create output image with transparency
    subject = Image.new("RGBA", output_size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(subject)
    
    dot_radius = pixel_size // 2
    
    # Build pixel by pixel
    for row in range(grid_rows):
        for col in range(grid_cols):
            # Check if this pixel is part of the subject
            if mask_resized[row, col] < 128:
                continue  # Skip background pixels
            
            # Check if we should draw a dot at this position
            if dots[row, col]:
                # Calculate center position
                cx = col * pixel_size + dot_radius
                cy = row * pixel_size + dot_radius
                
                # Draw the dot
                x0 = cx - dot_radius
                y0 = cy - dot_radius
                x1 = cx + dot_radius
                y1 = cy + dot_radius
                draw.ellipse([x0, y0, x1, y1], fill=dot_color + (255,))
    
    return subject


def rgb_to_hex(rgb):
    """Convert RGB tuple to hex color string."""
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def generate_svg(
    width,
    height,
    bg_color,
    dot_color,
    pixel_size,
    bg_spacing,
    grayscale,
    alpha_mask,
    gamma,
    contrast,
    brightness,
    highlights,
    extract_subject_flag,
):
    """
    Generate SVG content with halftone dots.
    Returns SVG as a string.
    """
    # Calculate grid dimensions
    grid_cols = width // pixel_size
    grid_rows = height // pixel_size
    
    # Resize grayscale and mask to match grid
    grayscale_resized = np.array(
        Image.fromarray(grayscale).resize((grid_cols, grid_rows), Image.Resampling.BILINEAR)
    )
    mask_resized = np.array(
        Image.fromarray(alpha_mask).resize((grid_cols, grid_rows), Image.Resampling.BILINEAR)
    )
    
    # Apply ordered dithering
    dots = apply_ordered_dithering(grayscale_resized, gamma, contrast, brightness, highlights)
    
    dot_radius = pixel_size / 2
    bg_hex = rgb_to_hex(bg_color)
    dot_hex = rgb_to_hex(dot_color)
    
    # Start SVG
    svg_parts = [
        f'<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'  <rect width="100%" height="100%" fill="{bg_hex}"/>',
    ]
    
    # Add background dots (outside subject area)
    if extract_subject_flag:
        svg_parts.append('  <g id="background-dots">')
        for y in range(0, height, bg_spacing):
            for x in range(0, width, bg_spacing):
                # Check if outside subject
                y_min = max(0, y - int(dot_radius))
                y_max = min(height, y + int(dot_radius) + 1)
                x_min = max(0, x - int(dot_radius))
                x_max = min(width, x + int(dot_radius) + 1)
                
                # Map to mask coordinates
                mask_y = int(y / height * alpha_mask.shape[0])
                mask_x = int(x / width * alpha_mask.shape[1])
                mask_y = min(mask_y, alpha_mask.shape[0] - 1)
                mask_x = min(mask_x, alpha_mask.shape[1] - 1)
                
                if alpha_mask[mask_y, mask_x] < 64:
                    svg_parts.append(f'    <circle cx="{x}" cy="{y}" r="{dot_radius}" fill="{dot_hex}"/>')
        svg_parts.append('  </g>')
    
    # Add subject dots
    svg_parts.append('  <g id="subject-dots">')
    for row in range(grid_rows):
        for col in range(grid_cols):
            # Check if part of subject
            if mask_resized[row, col] < 128:
                continue
            
            # Check if dot should be drawn
            if dots[row, col]:
                cx = col * pixel_size + dot_radius
                cy = row * pixel_size + dot_radius
                svg_parts.append(f'    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{dot_radius}" fill="{dot_hex}"/>')
    svg_parts.append('  </g>')
    
    # Close SVG
    svg_parts.append('</svg>')
    
    return '\n'.join(svg_parts)


def create_halftone_image(
    input_path,
    output_path,
    background_color=None,
    dot_color=None,
    pixel_size=None,
    background_dot_spacing=None,
    gamma=None,
    contrast=None,
    brightness=None,
    highlights=None,
    scale=None,
    extract_subject_flag=True,
):
    """
    Create a halftone image with:
    1. Subject extraction
    2. Dotted background
    3. Pixel-by-pixel dithered subject overlay
    """
    # Use config defaults if not specified
    bg_color = background_color or CONFIG["background_color"]
    d_color = dot_color or CONFIG["dot_color"]
    px_size = pixel_size or CONFIG["pixel_size"]
    bg_spacing = background_dot_spacing or CONFIG["background_dot_spacing"]
    g = gamma if gamma is not None else CONFIG["gamma"]
    c = contrast if contrast is not None else CONFIG["contrast"]
    b = brightness if brightness is not None else CONFIG["brightness"]
    h = highlights if highlights is not None else CONFIG["highlights"]
    s = scale if scale is not None else CONFIG["scale"]
    
    # Load image
    original = Image.open(input_path).convert("RGB")
    width, height = original.size
    
    # Apply scale factor
    if s != 1.0:
        width = int(width * s)
        height = int(height * s)
        print(f"Scaling output to {width}x{height}")
    
    # Adjust dimensions to be divisible by pixel_size
    new_width = (width // px_size) * px_size
    new_height = (height // px_size) * px_size
    
    if extract_subject_flag and SAM_AVAILABLE:
        # Extract subject
        print("Extracting subject...")
        _, grayscale, alpha_mask = extract_subject(input_path)
        
        # Resize grayscale and mask to new dimensions
        grayscale = np.array(
            Image.fromarray(grayscale).resize((new_width, new_height), Image.Resampling.BILINEAR)
        )
        alpha_mask = np.array(
            Image.fromarray(alpha_mask).resize((new_width, new_height), Image.Resampling.BILINEAR)
        )
    else:
        # Use entire image
        grayscale = np.array(
            original.resize((new_width, new_height), Image.Resampling.BILINEAR).convert("L")
        )
        alpha_mask = np.ones((new_height, new_width), dtype=np.uint8) * 255
    
    # Step 1: Create background
    if extract_subject_flag:
        # Create dotted background (dots only appear outside subject area)
        print("Creating dotted background...")
        background = create_dotted_background(
            new_width, new_height, px_size, bg_spacing, bg_color, d_color,
            subject_mask=alpha_mask
        )
    else:
        # No extraction - just solid background (no dots)
        print("Creating solid background...")
        background = Image.new("RGB", (new_width, new_height), bg_color)
    
    # Step 2: Build dithered subject
    print("Building dithered subject...")
    subject = build_dithered_subject(
        grayscale,
        alpha_mask,
        (new_width, new_height),
        px_size,
        d_color,
        g,
        c,
        b,
        h
    )
    
    # Check if SVG output is requested
    if output_path.lower().endswith(".svg"):
        print("Generating SVG...")
        svg_content = generate_svg(
            new_width,
            new_height,
            bg_color,
            d_color,
            px_size,
            bg_spacing,
            grayscale,
            alpha_mask,
            g,
            c,
            b,
            h,
            extract_subject_flag,
        )
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(svg_content)
        print(f"Saved to {output_path}")
        return
    
    # Step 3: Composite subject on top of background (raster output)
    print("Compositing final image...")
    final = Image.alpha_composite(background.convert("RGBA"), subject)
    
    # Save result
    if output_path.lower().endswith(".jpg") or output_path.lower().endswith(".jpeg"):
        final = final.convert("RGB")
    final.save(output_path)
    print(f"Saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Create pixel-by-pixel halftone dithered images"
    )
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument(
        "--bg",
        type=str,
        help="Background color as R,G,B (e.g., 171,196,255)",
    )
    parser.add_argument(
        "--dot",
        type=str,
        help="Dot color as R,G,B (e.g., 0,18,51)",
    )
    parser.add_argument(
        "--pixel-size",
        type=int,
        default=CONFIG["pixel_size"],
        help=f"Size of each output pixel/dot (default: {CONFIG['pixel_size']})",
    )
    parser.add_argument(
        "--bg-spacing",
        type=int,
        default=CONFIG["background_dot_spacing"],
        help=f"Spacing between background dots (default: {CONFIG['background_dot_spacing']})",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=CONFIG["gamma"],
        help=f"Gamma correction (default: {CONFIG['gamma']})",
    )
    parser.add_argument(
        "--contrast",
        type=float,
        default=CONFIG["contrast"],
        help=f"Contrast enhancement factor (default: {CONFIG['contrast']})",
    )
    parser.add_argument(
        "--brightness",
        type=float,
        default=CONFIG["brightness"],
        help=f"Brightness adjustment -1 to 1, 0=auto-detect (default: {CONFIG['brightness']})",
    )
    parser.add_argument(
        "--highlights",
        type=float,
        default=CONFIG["highlights"],
        help=f"Highlights boost, >1=brighter highlights (default: {CONFIG['highlights']})",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=CONFIG["scale"],
        help=f"Output resolution scale factor (default: {CONFIG['scale']})",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Don't extract subject - apply effect to entire image",
    )

    args = parser.parse_args()

    bg_color = tuple(map(int, args.bg.split(","))) if args.bg else None
    dot_color = tuple(map(int, args.dot.split(","))) if args.dot else None

    create_halftone_image(
        args.input,
        args.output,
        background_color=bg_color,
        dot_color=dot_color,
        pixel_size=args.pixel_size,
        background_dot_spacing=args.bg_spacing,
        gamma=args.gamma,
        contrast=args.contrast,
        brightness=args.brightness,
        highlights=args.highlights,
        scale=args.scale,
        extract_subject_flag=not args.no_extract,
    )


if __name__ == "__main__":
    main()
