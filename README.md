# Transcale

<p>
  <span>English</span> | <a href="README_zh-CN.md">简体中文</a>
</p>

> **Fidelity-First Transformer Image Super-Resolution & Optimization Pipeline**
> 
> A robust, memory-safe, and modular command-line pipeline designed to bridge state-of-the-art academic Transformer SR models with production-grade image restoration and asset management.

---

## 🛠️ Key Engineering Features

*   **🛡️ Memory-Safe Chunking & Hardware Autodetect**
    Eliminates GPU Out-of-Memory (OOM) errors on large images. Transcale uses a **"GPU Compute, CPU Assemble"** memory-handling architecture. It divides massive images into smaller tiles (e.g., 512px) for GPU inference, and instantly offloads computed patches onto host RAM (CPU) to build the canvas. 
    
*   **🧩 Seam-Free Blending Algorithm**
    Standard tile stitching often leaves visible boundary seams. Transcale implements a **mathematical overlapping mask (`output_scan_mask`) normalization**. By averaging overlapping pixels (e.g., 64px feathering zone), it perfectly eliminates tile boundaries and self-attention edge distortions.
    
*   **🌈 Wide-Gamut Color Preservation**
    Standard PyTorch tensor operations strip all original metadata. Transcale preserves color accuracy by using `ExifTool` to clone the exact **Display P3, AdobeRGB, or standard sRGB ICC profiles** and EXIF metadata from the source image to the upscaled result.
    
*   **📐 Fidelity-First Supersampling**
    Instead of using low-fidelity native 2x models, Transcale employs a graphics-centric supersampling strategy: upscaling image structures using SOTA native 4x Transformer weights, and downsampling the resulting canvas via a high-quality **Lanczos filter** to the requested target scale (e.g., 2.0x). This effectively avoids the unnatural "AI plastic/vector art" look.
    
*   **🔄 Graceful Degradation & Hard-decoupling**
    Designed to run seamlessly on minimal headless servers or containers. With the `--skip_post` flag active, Transcale silently bypasses all external post-processing dependencies (`oxipng`, `exiftool`, `media-sorter`) without triggering any dependency warnings.

---

## 🚀 Quick Start

### 1. Installation
Deploy Transcale on your Linux (Arch, Ubuntu, etc.) or macOS (Apple Silicon fully supported) environment:
```bash
git clone https://github.com/Cornfy/transcale.git
cd transcale

# Automatically align environment dependencies via modern "uv" package manager
chmod +x install.sh
./install.sh
```

### 2. Synchronize Models
Pull the recommended high-fidelity anime/real-world super-resolution weights from fast Hugging Face mirrors:
```bash
chmod +x download_models.sh
./download_models.sh
```

### 3. Usage
Place your source images inside `./Input`, then execute:
```bash
# Show help info
uv run process.py --help

# Dry-Run Mode (calculates tiles and flows without physical writes)
uv run process.py --drun

# Quick Start (defaults to Nomos8kDAT algorithm, 4x upscale)
uv run process.py

# Specify Model (AnimeSharp is recommended for 2D/Anime art)
uv run process.py --model 4x-AnimeSharp.pth

# Custom Settings (AnimeSharp, 2x output scale, 1024px tile size)
uv run process.py --model 4x-AnimeSharp.pth --scale 2.0 --tile 1024

# Pure SR Mode (bypasses all size compression, metadata, and archiving)
uv run process.py --skip_post
```

---

## 🧠 Model Recommendations

Run `uv run process.py -h` to print the rich model selection guide in your terminal.

| Model File | Best For / Style | Core Characteristics |
| :--- | :--- | :--- |
| **`4x-AnimeSharp.pth`** | 2D Anime, Line Art, Flat colors | Perfectly reconstructs clean, smooth lines; prevents color banding/posterization. |
| **`4x_fatal_Anime.pth`** | Detailed Anime, watercolor/thick paint | Preserves hand-drawn paper grains, watercolor transparency, and painterly brushstrokes. |
| **`4x-Swin2SR-Compressed.pth`** | Low-res web images, compressed screenshots | Specifically tuned on SwinV2 Transformer to clean heavy JPEG blocks and low-fidelity noise. |
| **`4x-Nomos8kDAT.pth`** | Real-world photos, landscapes, portraits | Trained on 8000 real degraded photos. Restores photorealistic textures with zero anime outline look. |

---

## ⚙️ External Toolchains (Optional but Recommended)

For optimal size compression and wide-gamut ICC profile cloning:
*   **Linux (Arch)**: `sudo pacman -S exiftool oxipng`
*   **macOS**: `brew install exiftool oxipng`

---

## ⚖️ License

Distributed under the [MIT License](LICENSE).

