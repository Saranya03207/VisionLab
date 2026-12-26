"""
VisionLab - Interactive Computer Vision Playground
====================================================
A Streamlit application for image processing using OpenCV.
"""

import io
import time
import numpy as np
import cv2
import streamlit as st
from PIL import Image

# ──────────────────────────────────────────────
# Page configuration
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="VisionLab",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        height: 42px;
        padding: 0 20px;
        border-radius: 6px 6px 0 0;
    }
    .metric-card {
        background: #1e1e2e;
        border-radius: 8px;
        padding: 10px 16px;
        margin: 4px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
ALLOWED_TYPES = ["png", "jpg", "jpeg", "bmp", "webp"]
MAX_FILE_MB = 20

# ──────────────────────────────────────────────
# Utility helpers
# ──────────────────────────────────────────────

def pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    """Convert a PIL image to a BGR NumPy array (OpenCV native format)."""
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    """Convert BGR NumPy array to RGB for Streamlit display."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def gray_to_rgb(gray: np.ndarray) -> np.ndarray:
    """Stack a single-channel image into 3-channel RGB for display."""
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def ndarray_to_png_bytes(img: np.ndarray) -> bytes:
    """
    Encode a NumPy array (RGB or RGBA) to PNG bytes suitable for
    Streamlit download buttons.
    """
    pil = Image.fromarray(img)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


def validate_image(uploaded_file) -> bool:
    """Return True if the file extension and size are acceptable."""
    ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_TYPES:
        st.error(f"Unsupported format '.{ext}'. Allowed: {ALLOWED_TYPES}")
        return False
    size_mb = uploaded_file.size / (1024 * 1024)
    if size_mb > MAX_FILE_MB:
        st.error(f"File is {size_mb:.1f} MB – maximum allowed is {MAX_FILE_MB} MB.")
        return False
    return True


def show_image_info(pil_img: Image.Image, uploaded_file):
    """Display image metadata in a compact metric row."""
    w, h = pil_img.size
    size_kb = uploaded_file.size / 1024
    ext = uploaded_file.name.rsplit(".", 1)[-1].upper()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Width", f"{w} px")
    c2.metric("Height", f"{h} px")
    c3.metric("Format", ext)
    c4.metric("Size", f"{size_kb:.1f} KB")


def download_button(img_rgb: np.ndarray, label: str, filename: str):
    """Render a Streamlit download button for a processed image."""
    png_bytes = ndarray_to_png_bytes(img_rgb)
    st.download_button(
        label=label,
        data=png_bytes,
        file_name=filename,
        mime="image/png",
        use_container_width=True,
    )


# ──────────────────────────────────────────────
# 1. Background Removal  (GrabCut)
# ──────────────────────────────────────────────

def remove_background_grabcut(
    bgr: np.ndarray,
    iter_count: int = 5,
    margin_pct: float = 0.05,
) -> np.ndarray:
    """
    Remove background using OpenCV GrabCut.

    Algorithm
    ---------
    GrabCut iteratively estimates foreground/background Gaussian Mixture
    Models. Starting from a rectangular seed that trims ``margin_pct`` from
    each border, the algorithm alternates between:
      1. Graph-cut segmentation (min-cut / max-flow).
      2. GMM parameter re-estimation.

    Complexity: O(W × H × iter_count)  per call.

    Returns
    -------
    RGBA image with background pixels set to alpha=0.
    """
    h, w = bgr.shape[:2]
    mx = max(1, int(w * margin_pct))
    my = max(1, int(h * margin_pct))
    rect = (mx, my, w - 2 * mx, h - 2 * my)

    mask = np.zeros((h, w), dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    cv2.grabCut(bgr, mask, rect, bgd_model, fgd_model, iter_count, cv2.GC_INIT_WITH_RECT)

    # Pixels labeled GC_FGD or GC_PR_FGD are foreground
    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    # Build RGBA output
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgba = cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA)
    rgba[:, :, 3] = fg_mask
    return rgba


# ──────────────────────────────────────────────
# 2. Denoising
# ──────────────────────────────────────────────

def denoise_gaussian(bgr: np.ndarray, ksize: int, sigma: float) -> np.ndarray:
    """
    Gaussian denoising via convolution with a Gaussian kernel.

    Complexity: O(W × H × ksize²) but separable → O(W × H × ksize).
    """
    ksize = ksize if ksize % 2 == 1 else ksize + 1  # must be odd
    return cv2.GaussianBlur(bgr, (ksize, ksize), sigma)


def denoise_median(bgr: np.ndarray, ksize: int) -> np.ndarray:
    """
    Median filter — robust to salt-and-pepper noise.

    Replaces each pixel with the median of its ksize×ksize neighbourhood.
    Complexity: O(W × H × ksize²).
    """
    ksize = ksize if ksize % 2 == 1 else ksize + 1
    return cv2.medianBlur(bgr, ksize)


def denoise_bilateral(
    bgr: np.ndarray, d: int, sigma_color: float, sigma_space: float
) -> np.ndarray:
    """
    Bilateral filter — edge-preserving smoothing.

    Weights neighbours by both spatial proximity AND color similarity,
    so edges are preserved while flat regions are smoothed.
    Complexity: O(W × H × d²).
    """
    return cv2.bilateralFilter(bgr, d, sigma_color, sigma_space)


def denoise_bayesian(bgr: np.ndarray, patch_size: int = 7, noise_std: float = 15.0) -> np.ndarray:
    """
    Bayesian denoising using a Gaussian noise model with local patch priors.

    Model
    -----
    Assumes:  y = x + n,  n ~ N(0, noise_std²)
    For each pixel neighbourhood of size patch_size×patch_size we estimate
    the local signal variance σ_x² from the observed patch variance σ_y²:

        σ_x² = max(0, σ_y² - noise_std²)

    The Wiener-optimal estimate for the clean pixel is:

        x̂ = μ_local + (σ_x² / σ_y²) * (y - μ_local)

    where μ_local is the patch mean.  This is equivalent to the classic
    Wiener filter applied patch-by-patch (local adaptive Wiener filter).

    Complexity: O(W × H × patch_size²) with integral-image acceleration.
    """
    if patch_size % 2 == 0:
        patch_size += 1
    noise_var = noise_std ** 2

    # Work in float32 on each channel independently
    result = np.empty_like(bgr, dtype=np.float32)
    bgr_f = bgr.astype(np.float32)
    pad = patch_size // 2

    for c in range(3):
        ch = bgr_f[:, :, c]
        # Local mean via box filter (integral image under the hood)
        local_mean = cv2.boxFilter(ch, ddepth=-1, ksize=(patch_size, patch_size))
        # Local variance
        local_sq_mean = cv2.boxFilter(ch ** 2, ddepth=-1, ksize=(patch_size, patch_size))
        local_var = local_sq_mean - local_mean ** 2
        local_var = np.maximum(local_var, 0.0)
        # Signal variance estimate
        signal_var = np.maximum(local_var - noise_var, 0.0)
        # Wiener gain
        gain = np.where(local_var > 0, signal_var / (local_var + 1e-8), 1.0)
        result[:, :, c] = local_mean + gain * (ch - local_mean)

    return np.clip(result, 0, 255).astype(np.uint8)


# ──────────────────────────────────────────────
# 3. Enhancement
# ──────────────────────────────────────────────

def adjust_brightness_contrast(bgr: np.ndarray, alpha: float, beta: int) -> np.ndarray:
    """
    Linear brightness/contrast adjustment.

    output = alpha * input + beta
    alpha > 1 → more contrast, beta > 0 → brighter.
    Complexity: O(W × H).
    """
    return cv2.convertScaleAbs(bgr, alpha=alpha, beta=beta)


def sharpen(bgr: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """
    Unsharp masking: add scaled Laplacian back to the image.

    Complexity: O(W × H).
    """
    kernel = np.array(
        [[ 0, -1,  0],
         [-1,  5, -1],
         [ 0, -1,  0]], dtype=np.float32
    )
    # Blend between original and sharpened
    sharpened = cv2.filter2D(bgr, -1, kernel)
    return cv2.addWeighted(bgr, 1 - strength, sharpened, strength, 0)


def to_grayscale(bgr: np.ndarray) -> np.ndarray:
    """Convert to grayscale (returned as 3-channel for uniform display)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def histogram_equalization(bgr: np.ndarray) -> np.ndarray:
    """
    Global histogram equalization on the Y channel (YCrCb space).

    Redistributes intensity levels to span the full 0-255 range.
    Complexity: O(W × H).
    """
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def clahe_enhancement(bgr: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """
    CLAHE — Contrast Limited Adaptive Histogram Equalization.

    Applies equalization on small tiles to avoid over-amplifying noise.
    clip_limit caps the histogram bins before redistribution.
    Complexity: O(W × H).
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


# ──────────────────────────────────────────────
# 4. Edge Detection
# ──────────────────────────────────────────────

def edge_canny(bgr: np.ndarray, low: int, high: int, aperture: int) -> np.ndarray:
    """
    Canny edge detector.

    Pipeline: Gaussian smoothing → Sobel gradients → non-maximum suppression
    → double thresholding → edge tracking by hysteresis.
    Complexity: O(W × H).
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, low, high, apertureSize=aperture)
    return gray_to_rgb(edges)


def edge_sobel(bgr: np.ndarray, ksize: int) -> np.ndarray:
    """
    Sobel operator — first-order gradient magnitude.

    |G| ≈ |Gx| + |Gy|  (L1 approximation for speed).
    Complexity: O(W × H × ksize²).
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    mag = cv2.magnitude(gx, gy)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return gray_to_rgb(mag)


def edge_laplacian(bgr: np.ndarray, ksize: int) -> np.ndarray:
    """
    Laplacian operator — second-order derivative, detects zero-crossings.

    More sensitive to noise than Sobel; often used after Gaussian blur.
    Complexity: O(W × H × ksize²).
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize)
    lap = cv2.normalize(np.abs(lap), None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return gray_to_rgb(lap)


# ──────────────────────────────────────────────
# 5. Segmentation
# ──────────────────────────────────────────────

def segment_binary(bgr: np.ndarray, threshold: int) -> np.ndarray:
    """Global binary threshold: pixel > threshold → 255, else 0."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    return gray_to_rgb(binary)


def segment_adaptive(bgr: np.ndarray, block_size: int, C: int) -> np.ndarray:
    """
    Adaptive threshold: threshold computed locally per block_size×block_size region.

    Better than global threshold for uneven illumination.
    """
    block_size = block_size if block_size % 2 == 1 else block_size + 1
    block_size = max(3, block_size)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    result = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, C
    )
    return gray_to_rgb(result)


def segment_otsu(bgr: np.ndarray) -> np.ndarray:
    """
    Otsu's method: automatically selects the optimal global threshold
    by minimizing intra-class intensity variance.
    Complexity: O(W × H).
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return gray_to_rgb(binary)


# ──────────────────────────────────────────────
# UI Sections
# ──────────────────────────────────────────────

def render_comparison(original_bgr: np.ndarray, processed: np.ndarray, title: str, filename: str):
    """
    Display original and processed images side-by-side with a download button.
    ``processed`` may be RGB, BGR, or RGBA — we detect and handle each case.
    """
    st.subheader(title)
    col_orig, col_proc = st.columns(2)

    with col_orig:
        st.caption("Original")
        st.image(bgr_to_rgb(original_bgr), use_container_width=True)

    with col_proc:
        st.caption("Processed")
        # Determine how to display
        if processed.ndim == 3 and processed.shape[2] == 4:
            # RGBA — display as-is; download as PNG to preserve transparency
            st.image(processed, use_container_width=True)
            download_img = processed
        elif processed.ndim == 3 and processed.shape[2] == 3:
            # Already RGB (edge/seg functions return gray_to_rgb which is RGB)
            st.image(processed, use_container_width=True)
            download_img = processed
        else:
            st.image(processed, use_container_width=True)
            download_img = processed

        download_button(download_img, "⬇ Download Result", filename)


def tab_background_removal(bgr: np.ndarray):
    st.header("Background Removal — GrabCut")
    st.info(
        "GrabCut uses an iterative Graph Cut + Gaussian Mixture Model approach. "
        "A rectangular region defines the initial foreground seed."
    )
    with st.sidebar:
        st.subheader("GrabCut Parameters")
        iterations = st.slider("Iterations", 1, 15, 5,
                               help="More iterations → better mask, slower processing.")
        margin = st.slider("Border margin %", 1, 20, 5,
                           help="Percentage of image border assumed to be background.")

    if st.button("🚀 Run Background Removal", use_container_width=True):
        with st.spinner("Running GrabCut segmentation…"):
            t0 = time.time()
            rgba = remove_background_grabcut(bgr, iterations, margin / 100)
            elapsed = time.time() - t0
        st.success(f"Done in {elapsed:.2f}s")
        render_comparison(bgr, rgba, "GrabCut Result", "bg_removed.png")
        st.caption(
            f"Parameters: iterations={iterations}, margin={margin}%  |  "
            "Output: RGBA PNG (transparent background)"
        )


def tab_denoising(bgr: np.ndarray):
    st.header("Image Denoising")
    with st.sidebar:
        st.subheader("Denoising Algorithm")
        algo = st.selectbox(
            "Algorithm",
            ["Gaussian", "Median", "Bilateral", "Bayesian (Wiener)"],
        )
        st.markdown("---")
        if algo == "Gaussian":
            ksize = st.slider("Kernel size", 3, 31, 5, step=2)
            sigma = st.slider("Sigma", 0.1, 10.0, 1.5)
        elif algo == "Median":
            ksize = st.slider("Kernel size", 3, 21, 5, step=2)
        elif algo == "Bilateral":
            d = st.slider("Diameter (d)", 3, 25, 9, step=2)
            sigma_color = st.slider("Sigma Color", 10, 200, 75)
            sigma_space = st.slider("Sigma Space", 10, 200, 75)
        else:  # Bayesian
            patch_size = st.slider("Patch size", 3, 15, 7, step=2)
            noise_std = st.slider("Noise std", 1.0, 50.0, 15.0)

    if st.button("🚀 Apply Denoising", use_container_width=True):
        with st.spinner("Processing…"):
            t0 = time.time()
            if algo == "Gaussian":
                result = denoise_gaussian(bgr, ksize, sigma)
                params = f"kernel={ksize}×{ksize}, σ={sigma}"
            elif algo == "Median":
                result = denoise_median(bgr, ksize)
                params = f"kernel={ksize}×{ksize}"
            elif algo == "Bilateral":
                result = denoise_bilateral(bgr, d, sigma_color, sigma_space)
                params = f"d={d}, σ_color={sigma_color}, σ_space={sigma_space}"
            else:
                result = denoise_bayesian(bgr, patch_size, noise_std)
                params = f"patch={patch_size}×{patch_size}, noise_std={noise_std}"
            elapsed = time.time() - t0

        st.success(f"Done in {elapsed:.2f}s")
        render_comparison(bgr, bgr_to_rgb(result), f"{algo} Denoising", "denoised.png")
        st.caption(f"Parameters: {params}")


def tab_enhancement(bgr: np.ndarray):
    st.header("Image Enhancement")
    with st.sidebar:
        st.subheader("Enhancement Method")
        method = st.selectbox(
            "Method",
            [
                "Brightness & Contrast",
                "Sharpening",
                "Grayscale",
                "Histogram Equalization",
                "CLAHE",
            ],
        )
        st.markdown("---")
        if method == "Brightness & Contrast":
            alpha = st.slider("Contrast (α)", 0.5, 3.0, 1.0, step=0.05)
            beta = st.slider("Brightness (β)", -100, 100, 0)
        elif method == "Sharpening":
            strength = st.slider("Strength", 0.0, 1.0, 0.5, step=0.05)
        elif method == "CLAHE":
            clip_limit = st.slider("Clip Limit", 0.5, 10.0, 2.0, step=0.5)
            tile_size = st.slider("Tile Grid Size", 4, 32, 8, step=4)

    if st.button("🚀 Apply Enhancement", use_container_width=True):
        with st.spinner("Processing…"):
            t0 = time.time()
            if method == "Brightness & Contrast":
                result = adjust_brightness_contrast(bgr, alpha, beta)
                params = f"α={alpha}, β={beta}"
            elif method == "Sharpening":
                result = sharpen(bgr, strength)
                params = f"strength={strength}"
            elif method == "Grayscale":
                result = to_grayscale(bgr)
                params = "grayscale"
            elif method == "Histogram Equalization":
                result = histogram_equalization(bgr)
                params = "global equalization on Y channel"
            else:
                result = clahe_enhancement(bgr, clip_limit, tile_size)
                params = f"clip_limit={clip_limit}, tile={tile_size}×{tile_size}"
            elapsed = time.time() - t0

        st.success(f"Done in {elapsed:.2f}s")
        render_comparison(bgr, bgr_to_rgb(result), f"{method}", "enhanced.png")
        st.caption(f"Parameters: {params}")


def tab_edge_detection(bgr: np.ndarray):
    st.header("Edge Detection")
    with st.sidebar:
        st.subheader("Edge Detector")
        detector = st.selectbox("Detector", ["Canny", "Sobel", "Laplacian"])
        st.markdown("---")
        if detector == "Canny":
            low = st.slider("Low threshold", 0, 255, 50)
            high = st.slider("High threshold", 0, 255, 150)
            aperture = st.select_slider("Aperture size", [3, 5, 7], value=3)
        elif detector == "Sobel":
            ksize = st.select_slider("Kernel size", [1, 3, 5, 7], value=3)
        else:  # Laplacian
            ksize = st.select_slider("Kernel size", [1, 3, 5, 7], value=3)

    if st.button("🚀 Detect Edges", use_container_width=True):
        with st.spinner("Processing…"):
            t0 = time.time()
            if detector == "Canny":
                result = edge_canny(bgr, low, high, aperture)
                params = f"low={low}, high={high}, aperture={aperture}"
            elif detector == "Sobel":
                result = edge_sobel(bgr, ksize)
                params = f"ksize={ksize}"
            else:
                result = edge_laplacian(bgr, ksize)
                params = f"ksize={ksize}"
            elapsed = time.time() - t0

        st.success(f"Done in {elapsed:.2f}s")
        render_comparison(bgr, result, f"{detector} Edges", "edges.png")
        st.caption(f"Parameters: {params}")


def tab_segmentation(bgr: np.ndarray):
    st.header("Image Segmentation")
    with st.sidebar:
        st.subheader("Segmentation Method")
        method = st.selectbox("Method", ["Binary", "Adaptive", "Otsu"])
        st.markdown("---")
        if method == "Binary":
            threshold = st.slider("Threshold", 0, 255, 127)
        elif method == "Adaptive":
            block_size = st.slider("Block size", 3, 99, 11, step=2)
            C = st.slider("Constant C", -20, 20, 2)

    if st.button("🚀 Segment Image", use_container_width=True):
        with st.spinner("Processing…"):
            t0 = time.time()
            if method == "Binary":
                result = segment_binary(bgr, threshold)
                params = f"threshold={threshold}"
            elif method == "Adaptive":
                result = segment_adaptive(bgr, block_size, C)
                params = f"block_size={block_size}, C={C}"
            else:
                result = segment_otsu(bgr)
                params = "auto threshold (Otsu)"
            elapsed = time.time() - t0

        st.success(f"Done in {elapsed:.2f}s")
        render_comparison(bgr, result, f"{method} Segmentation", "segmented.png")
        st.caption(f"Parameters: {params}")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    # ── Sidebar header ──
    with st.sidebar:
        st.image(
            "https://img.icons8.com/fluency/96/microscope.png",
            width=64,
        )
        st.title("VisionLab")
        st.caption("Interactive CV Playground")
        st.markdown("---")

    # ── Main header ──
    st.title("🔬 VisionLab — Computer Vision Playground")
    st.markdown("Upload an image, pick a processing category, tune parameters, and download results.")

    # ── File upload ──
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=ALLOWED_TYPES,
        help=f"Supported: {', '.join(t.upper() for t in ALLOWED_TYPES)}. Max {MAX_FILE_MB} MB.",
    )

    if uploaded_file is None:
        st.info("👆 Upload an image to get started.")
        st.stop()

    if not validate_image(uploaded_file):
        st.stop()

    # ── Load & cache image in session state ──
    if (
        "image_name" not in st.session_state
        or st.session_state.image_name != uploaded_file.name
    ):
        pil_img = Image.open(uploaded_file)
        st.session_state.pil_img = pil_img
        st.session_state.bgr = pil_to_bgr(pil_img)
        st.session_state.image_name = uploaded_file.name

    pil_img: Image.Image = st.session_state.pil_img
    bgr: np.ndarray = st.session_state.bgr

    # Validate minimum dimensions
    h, w = bgr.shape[:2]
    if w < 10 or h < 10:
        st.error("Image is too small (minimum 10×10 pixels).")
        st.stop()

    # ── Image info ──
    with st.expander("📋 Image Information", expanded=True):
        col_info, col_preview = st.columns([2, 3])
        with col_info:
            show_image_info(pil_img, uploaded_file)
        with col_preview:
            st.image(bgr_to_rgb(bgr), caption="Original Image", use_container_width=True)

    st.markdown("---")

    # ── Processing tabs ──
    tabs = st.tabs([
        "✂️ Background Removal",
        "🔇 Denoising",
        "✨ Enhancement",
        "📐 Edge Detection",
        "🎯 Segmentation",
    ])

    with tabs[0]:
        tab_background_removal(bgr)
    with tabs[1]:
        tab_denoising(bgr)
    with tabs[2]:
        tab_enhancement(bgr)
    with tabs[3]:
        tab_edge_detection(bgr)
    with tabs[4]:
        tab_segmentation(bgr)


if __name__ == "__main__":
    main()
