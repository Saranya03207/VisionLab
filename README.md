# 🔬 VisionLab — Interactive Computer Vision Playground

A fully local, browser-based image-processing application built with **Streamlit** and **OpenCV**.  
Upload any image, tune parameters with live sliders, and download processed results — no cloud, no paid APIs.

---

## Features

| Category | Algorithms |
|---|---|
| **Background Removal** | GrabCut (OpenCV) — extensible for U²-Net / MODNet |
| **Denoising** | Gaussian · Median · Bilateral · Bayesian / local Wiener |
| **Enhancement** | Brightness & Contrast · Sharpening · Grayscale · Histogram Equalization · CLAHE |
| **Edge Detection** | Canny · Sobel · Laplacian |
| **Segmentation** | Binary · Adaptive · Otsu |

Additional capabilities:
- Supports PNG, JPG, JPEG, BMP, WEBP (up to 20 MB)
- Side-by-side original vs. processed visualisation
- One-click PNG download for every result
- Processing time shown after each operation
- Transparent-background PNG output from GrabCut

---

## Architecture

```
Browser (Streamlit UI)
        │
        ▼
   app.py (single-file application)
        │
        ├── Image I/O       — Pillow ↔ NumPy ↔ OpenCV
        ├── Processing      — OpenCV + NumPy (pure-Python Bayesian filter)
        └── UI rendering    — Streamlit tabs, sliders, download buttons
```

All processing happens synchronously in the Streamlit server process.  
Session state caches the loaded image so re-renders don't reload from disk.

---

## Folder Structure

```
visionlab/
├── app.py                          # Complete application
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Production container
├── README.md                       # This file
└── .github/
    └── workflows/
        └── containerize.yml        # CI/CD — build & push to GHCR
```

---

## Local Installation

### Prerequisites
- Python 3.11 or newer
- `pip`

### 1 — Clone the repository

```bash
git clone https://github.com/<your-username>/visionlab.git
cd visionlab
```

### 2 — Create and activate a virtual environment

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (CMD)**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### 3 — Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4 — Run the application

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Docker

### Build the image

```bash
docker build -t visionlab:latest ./visionlab
```

### Run the container

```bash
docker run -p 8501:8501 visionlab:latest
```

Open **http://localhost:8501**.

### Run with a custom port

```bash
docker run -p 9000:8501 visionlab:latest
# then open http://localhost:9000
```

---

## GHCR Publishing

The GitHub Actions workflow (`containerize.yml`) runs automatically on every push to `main`.

### Manual trigger

1. Go to **Actions → Build & Push to GHCR**.
2. Click **Run workflow**.

### Pull the published image

```bash
docker pull ghcr.io/<github-username>/visionlab:latest
docker run -p 8501:8501 ghcr.io/<github-username>/visionlab:latest
```

### Required repository settings

| Setting | Value |
|---|---|
| `GITHUB_TOKEN` permissions | `packages: write` (set in workflow) |
| Package visibility | Set to **Public** in *GitHub → Packages* if you want unauthenticated pulls |

---

## Algorithm Notes

### GrabCut — O(W × H × iterations)
Alternates between Graph Cut (min-cut/max-flow) and GMM re-estimation.  
Increase iterations for cleaner masks at the cost of speed.

### Bilateral Filter — O(W × H × d²)
Weights neighbours by spatial distance **and** colour similarity, so edges are preserved while flat areas are smoothed.

### Bayesian / Local Wiener Filter — O(W × H × patch²)
Assumes additive Gaussian noise `y = x + n`.  
Estimates local signal variance `σ_x² = max(0, σ_y² − σ_n²)` and applies:  
`x̂ = μ + (σ_x²/σ_y²)(y − μ)`  
Implemented with OpenCV box filters (integral-image acceleration).

### CLAHE — O(W × H)
Splits the image into tiles and equalises each independently, capping histogram bins at `clip_limit` to prevent noise amplification.

### Otsu Thresholding — O(W × H)
Exhaustive search over 256 candidate thresholds; selects the value that minimises weighted intra-class variance.

---

## Example Screenshots

> _Add screenshots here after running the application._

| Original | Background Removed |
|---|---|
| _(screenshot)_ | _(screenshot)_ |

| Gaussian Denoised | Canny Edges |
|---|---|
| _(screenshot)_ | _(screenshot)_ |

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| streamlit | 1.40.2 | Web UI framework |
| opencv-python-headless | 4.10.0.84 | Image processing |
| numpy | 1.26.4 | Array operations |
| Pillow | 10.4.0 | Image I/O |
| scipy | 1.14.1 | (available for future filters) |

---

## License

MIT
