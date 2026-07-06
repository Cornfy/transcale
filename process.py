import os
import sys
import argparse
import subprocess
import shutil
from pathlib import Path
from PIL import Image

# === Warning Filter (Silences PyTorch's meshgrid deprecation warnings) ===
import warnings
warnings.filterwarnings("ignore", category=UserWarning, message=".*torch.meshgrid.*")
# ==================================================================

import torch
import torchvision.transforms as T
from spandrel import ModelLoader

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn, MofNCompleteColumn

console = Console()

# ==============================================================================
# 1. Environment & Configuration Module
# ==============================================================================

def parse_arguments():
    """Parse command line arguments with embedded model selection guide."""
    
    usage_epilog = """
Examples:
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
"""

    parser = argparse.ArgumentParser(
        description="🔧 Transcale: Transformer Super-Resolution & Asset Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=usage_epilog
    )
    parser.add_argument('--input', type=str, default='./Input', help='Input directory containing source images')
    parser.add_argument('--output', type=str, default='./Optimized', help='Output directory for optimized results')
    parser.add_argument('--model', type=str, default='4x-Nomos8kDAT.pth', help='Model filename or absolute path')
    parser.add_argument('--tile', type=int, default=512, help='Tile window size (in pixels)')
    parser.add_argument('--scale', type=float, default=4.0, help='Target output scale multiplier')
    parser.add_argument('--skip_post', action='store_true', help='Skip all post-processing (compression, metadata, mtime, archive)')
    parser.add_argument('--drun', action='store_true', help='Enable dry-run mode')

    # Inject premium English Model Guide when executing -h or --help
    if len(sys.argv) > 1 and sys.argv[1] in ('-h', '--help'):
        parser.print_help()
        print("\n" + "="*80)

        guide_text = (
            "[bold magenta]💡 Recommended Models for Different Scenarios:[/bold magenta]\n\n"
            "  [bold cyan]1. 4x-AnimeSharp.pth[/bold cyan] (Balanced Line Art & Soft Gradients for Anime)\n"
            "     [dim]• Features: Optimized specifically for 2D illustrations. Cleans line edges without color banding.[/dim]\n"
            "     [yellow]👉 Best For: Flat illustrations, manga scans, and high-contrast digital art.[/yellow]\n\n"
            "  [bold cyan]2. 4x_fatal_Anime.pth[/bold cyan] (Watercolor & Painterly Detail Preserver)\n"
            "     [dim]• Features: Keeps painterly brushstrokes, watercolor transparency, and subtle paper textures.[/dim]\n"
            "     [yellow]👉 Best For: Highly detailed/thick-painted illustrations, sketch art, and vintage manga.[/yellow]\n\n"
            "  [bold cyan]3. 4x-Swin2SR-Compressed.pth[/bold cyan] (Official SwinV2 Compression Artifact Remover)\n"
            "     [dim]• Features: Heavily trained on JPEG compressions. Removes grid lines, noise, and scaling artifacts.[/dim]\n"
            "     [yellow]👉 Best For: Low-resolution web images, highly-compressed screenshots, and memes.[/yellow]\n\n"
            "  [bold cyan]4. 4x-Nomos8kDAT.pth[/bold cyan] (Dual Attention Transformer for Real-World Photos)\n"
            "     [dim]• Features: Trained on 8000 real degraded photos. Denoises and restores photorealistic textures naturally.[/dim]\n"
            "     [yellow]👉 Best For: Smartphone photos, landscapes, portraits, and macro objects.[/yellow]\n"
        )
        console.print(Panel(guide_text, title="[bold magenta]🧠 Core Upscaling Weights Guide[/bold magenta]", border_style="magenta"))
        sys.exit(0)

    return parser.parse_args()


def detect_device():
    """Detect computing hardware dynamically."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
        use_gpu = True
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        device_name = "Apple Silicon macOS (MPS)"
        use_gpu = True
    else:
        device = torch.device("cpu")
        device_name = "CPU Vector Acceleration"
        use_gpu = False
    return device, device_name, use_gpu


def check_system_dependencies(skip_post):
    """
    Validate availability of external command line utilities.
    Implements graceful degradation: skips corresponding post-processing without halting the core pipeline.
    """
    if skip_post:
        return False, False, False

    has_exiftool = bool(shutil.which("exiftool"))
    has_oxipng = bool(shutil.which("oxipng"))
    has_sorter = bool(shutil.which("media-sorter"))

    missing_helpers = []
    if not has_exiftool:
        missing_helpers.append("[yellow]exiftool[/yellow] (for cloning wide-gamut ICC profiles and EXIF metadata)")
    if not has_oxipng:
        missing_helpers.append("[yellow]oxipng[/yellow] (Rust-based lossless PNG optimizer)")

    if missing_helpers:
        warn_msg = "[yellow]⚠️ Notice: Some post-processing utilities are missing.[/yellow]\n\n"
        warn_msg += "To ensure a smooth core run, the pipeline has [bold green]automatically downgraded[/bold green] and will skip:\n"
        for item in missing_helpers:
            warn_msg += f"  - {item}\n"
        warn_msg += "\n[cyan]💡 For optimal compression and color space preservation, install them via package manager:[/cyan]\n"
        warn_msg += "  - Linux (Arch) Users: [bold green]sudo pacman -S exiftool oxipng[/bold green]\n"
        warn_msg += "  - macOS Users:        [bold green]brew install exiftool oxipng[/bold green]\n"

        console.print(Panel(warn_msg, title="[bold yellow]Post-Processing Downgraded[/bold yellow]", border_style="yellow"))
        print()

    if not has_sorter:
        console.print("[yellow]⚠️  Notice: 'media-sorter' was not found. Final asset sorting step will be skipped.[/yellow]\n")

    return has_exiftool, has_oxipng, has_sorter


def resolve_model_path(model_arg):
    """Locate and validate neural network weight files."""
    if os.path.exists(model_arg):
        return model_arg

    fallback_path = os.path.join("./.pth_models", model_arg)
    if os.path.exists(fallback_path):
        return fallback_path

    console.print(Panel(
        f"[red]❌ Model weights missing: {model_arg}[/red]\n\n"
        f"[yellow]Please place the weights inside './.pth_models/' or provide a valid path via --model.[/yellow]", 
        title="[bold red]Error[/bold red]",
        border_style="red"
    ))
    sys.exit(1)


# ==============================================================================
# 2. UI Display Module
# ==============================================================================

def print_dashboard(args, device_name, use_gpu, has_exiftool, has_oxipng, has_sorter, model_path):
    """Print the clean pipeline status dashboard."""
    table = Table(title="🎛️ Transcale: Transformer Super-Resolution Pipeline", title_style="bold magenta")
    table.add_column("Option", style="cyan", no_wrap=True)
    table.add_column("Status / Value", style="green")
    
    run_mode_str = "[bold yellow]🧪 DRY-RUN (Simulation)[/bold yellow]" if args.drun else "[bold green]🚀 PRODUCTION (Full Run)[/bold green]"
    table.add_row("Run Mode", run_mode_str)
    table.add_row("Device", f"{'🔥 GPU Accelerated' if use_gpu else '🧠 PURE CPU'} ({device_name})")
    table.add_row("Model Weight", os.path.basename(model_path))
    table.add_row("Tile & Overlap", f"Tile: {args.tile}px | Overlap: 64px")
    table.add_row("Target Scale", f"{args.scale}x (Dynamic Downsampling)" if args.scale != 4.0 else "4.0x (Native Output)")
    
    if args.skip_post:
        tools_str = "[yellow]⚠️ Post-processing skipped (Skip Post Active)[/yellow]"
    else:
        tools_str = f"ExifTool: {'✅' if has_exiftool else '❌'} | Oxipng: {'✅' if has_oxipng else '❌'} | Media-Sorter: {'✅' if has_sorter else '⚠️(Unavailable)'}"
        
    table.add_row("Toolchain", tools_str)
    console.print(table)
    print()


# ==============================================================================
# 3. Data Processing Module
# ==============================================================================

def get_input_images(input_dir):
    """Scan the input folder for supported image formats."""
    input_path_obj = Path(input_dir)
    valid_exts = {'.png', '.jpg', '.jpeg', '.webp'}
    if not input_path_obj.exists():
        return []
    return [str(p) for p in input_path_obj.iterdir() if p.suffix.lower() in valid_exts]


def load_and_preprocess_image(img_path):
    """Load image and standardize alpha channels (RGBA/LA) to white background."""
    raw_img = Image.open(img_path)
    w, h = raw_img.size

    if raw_img.mode in ('RGBA', 'LA') or (raw_img.mode == 'P' and 'transparency' in raw_img.info):
        bg = Image.new("RGB", raw_img.size, (255, 255, 255))
        bg.paste(raw_img, mask=raw_img.convert("RGBA").split()[3])
        img = bg
    else:
        img = raw_img.convert('RGB')
    return img, w, h


def get_tile_coords(full_size, tile_size, stride):
    """Pre-calculate mathematically seamless tile starting coordinates."""
    if full_size <= tile_size:
        return [0]
    coords = []
    pos = 0
    while pos + tile_size < full_size:
        coords.append(pos)
        pos += stride
    if coords[-1] != full_size - tile_size:
        coords.append(full_size - tile_size)
    return coords


# ==============================================================================
# 4. Neural Network Inference Module
# ==============================================================================

def load_sr_model(model_path, device):
    """Load neural network architecture with Spandrel."""
    with console.status("[bold yellow]📦 Deconstructing network topology...[/bold yellow]"):
        model = ModelLoader().load_from_file(model_path)
        model.to(device)
        model.eval()
    return model


def run_tiled_inference(model, img, device, tile_size, stride, native_scale, x_coords, y_coords, native_out_w, native_out_h):
    """
    Seamless tiled inference with overlap averaging.
    Uses CPU accumulation to conserve VRAM and avoid OOM issues on giant canvases.
    """
    w, h = img.size
    in_tensor = T.ToTensor()(img).unsqueeze(0).to(device)
    output_tensor = torch.zeros((1, 3, native_out_h, native_out_w), device="cpu")
    output_scan_mask = torch.zeros((1, 1, native_out_h, native_out_w), device="cpu")
    total_tiles = len(x_coords) * len(y_coords)

    with torch.no_grad():
        with Progress(
            TextColumn("    [magenta]└─ 🧠 Tensors Calculating...[/magenta]"),
            BarColumn(bar_width=40, style="black", complete_style="green"),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console
        ) as progress:
            tile_task = progress.add_task("Tiles", total=total_tiles)

            for y_start in y_coords:
                for x_start in x_coords:
                    y_end = min(y_start + tile_size, h)
                    x_end = min(x_start + tile_size, w)

                    crop_patch = in_tensor[:, :, y_start:y_end, x_start:x_end]

                    try:
                        output_patch = model(crop_patch)
                    except Exception:
                        output_patch = model.model(crop_patch) if hasattr(model, 'model') else model.__call__(crop_patch)

                    # Move computed patch to CPU RAM immediately to free up GPU VRAM
                    output_patch = output_patch.cpu()

                    oy_start, oy_end = y_start * native_scale, y_end * native_scale
                    ox_start, ox_end = x_start * native_scale, x_end * native_scale

                    output_tensor[:, :, oy_start:oy_end, ox_start:ox_end] += output_patch
                    output_scan_mask[:, :, oy_start:oy_end, ox_start:ox_end] += 1.0

                    progress.advance(tile_task)

    # Normalize overlapping zones and convert
    output_tensor /= output_scan_mask
    output_tensor = output_tensor.squeeze(0).clamp(0, 1)
    return T.ToPILImage()(output_tensor)


# ==============================================================================
# 5. Core Orchestration Pipeline
# ==============================================================================

def process_single_image(img_path, idx, total_images, model, device, args, native_scale, has_exiftool, has_oxipng):
    """Handles the lifecycle of a single image (load -> inference -> scale -> save -> post-process)."""
    img_name = os.path.basename(img_path)
    console.print(f"[bold blue]🎬 [{idx}/{total_images}] Processing: {img_name}[/bold blue]")

    img, w, h = load_and_preprocess_image(img_path)

    tile_size = args.tile
    overlap = 64
    stride = tile_size - overlap

    x_coords = get_tile_coords(w, tile_size, stride)
    y_coords = get_tile_coords(h, tile_size, stride)
    total_tiles = len(x_coords) * len(y_coords)

    native_out_w, native_out_h = w * native_scale, h * native_scale
    target_w, target_h = int(w * args.scale), int(h * args.scale)

    console.print(f"    [dim cyan]├─ 📊 Geometry: Original {w}x{h} -> Native Scale {native_out_w}x{native_out_h} | Total Tiles: {total_tiles}[/dim cyan]")

    # Resolve output path
    out_name = f"opt_{img_name}"
    if out_name.lower().endswith(('.jpg', '.jpeg', '.webp')):
        out_name = os.path.splitext(out_name)[0] + '.png'
    target_path = os.path.join(args.output, out_name)

    # Dry-Run Branch
    if args.drun:
        if args.scale != native_scale:
            console.print(f"    [dim yellow]├─ 📐 [Dry-Run] Resampling: {native_out_w}x{native_out_h} -> Lanczos to {target_w}x{target_h}[/dim yellow]")
        if not args.skip_post:
            run_post_process(img_path, target_path, console, has_exiftool, has_oxipng, dry_run=True)
        console.print(f"    [bold yellow]└─ 🧪 [Dry-Run] Dry-Run Passed -> Target path: {target_path}[/bold yellow]\n")
        return

    # Run Tiled Super-Resolution
    out_img = run_tiled_inference(
        model, img, device, tile_size, stride, native_scale, 
        x_coords, y_coords, native_out_w, native_out_h
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Downsampling / Resampling
    if args.scale != native_scale:
        console.print(f"    [dim cyan]├─ 📐 Resampling ({native_scale}x -> {args.scale}x): {target_w}x{target_h}[/dim cyan]")
        out_img = out_img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    out_img.save(target_path, format="PNG")

    # Run Post-Processing Pipeline
    if not args.skip_post:
        run_post_process(img_path, target_path, console, has_exiftool, has_oxipng, dry_run=False)
    console.print(f"    [bold green]└─ ✨ Saved -> {target_path}[/bold green]\n")


# ==============================================================================
# 6. Post-Processing & Archiving Modules
# ==============================================================================

def run_post_process(ref_path, target_path, console, has_exiftool, has_oxipng, dry_run=False):
    """Executes external size optimizations and metadata cloning (safely isolated)."""
    # 1. Lossless PNG Compression
    if has_oxipng:
        if dry_run:
            console.print("    [dim yellow]├─ 🧪 [Dry-Run] Scheduled: Oxipng lossless size optimization[/dim yellow]")
        else:
            console.print("    [dim cyan]├─ 📦 Optimizing Size (Oxipng)...[/dim cyan]")
            try:
                subprocess.run([
                    "oxipng", "-o", "4", "--strip", "safe", target_path
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception as e:
                console.print(f"    [red]⚠️ Oxipng exception: {e}[/red]")

    # 2. Preserve Exif Metadata & ICC profiles
    if has_exiftool:
        if dry_run:
            console.print("    [dim yellow]├─ 🧪 [Dry-Run] Scheduled: ExifTool ICC/EXIF profile restoration[/dim yellow]")
        else:
            console.print("    [dim cyan]├─ 🏷️  Preserving Metadata (ExifTool ICC/EXIF Clone)...[/dim cyan]")
            try:
                subprocess.run([
                    "exiftool", "-TagsFromFile", ref_path, 
                    "-all:all", "-icc_profile", "-overwrite_original", target_path
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception as e:
                console.print(f"    [red]⚠️ ExifTool exception: {e}[/red]")

    # 3. Synchronize mtime
    if dry_run:
        console.print("    [dim yellow]├─ 🧪 [Dry-Run] Scheduled: Synchronize physical timestamp (mtime)[/dim yellow]")
    else:
        console.print("    [dim cyan]├─ ⏱️  Synchronizing Timestamp (mtime sync)...[/dim cyan]")
        try:
            ref_stat = os.stat(ref_path)
            os.utime(target_path, (ref_stat.st_atime, ref_stat.st_mtime))
        except Exception as e:
            console.print(f"    [red]⚠️ Timestamp sync exception: {e}[/red]")


def finalize_assets(output_dir, skip_post, has_sorter, is_drun):
    """Final media library consolidation."""
    if skip_post or not has_sorter:
        return

    if is_drun:
        console.print(f"[bold yellow]🧪 [Dry-Run] Scheduled: media-sorter archive consolidation on {output_dir}[/bold yellow]")
    else:
        with console.status(f"[bold magenta]📁 Executing media archive (Media-Sorter)...[/bold magenta]"):
            try:
                subprocess.run([
                    "media-sorter", "-no-backup", "-yes", "-dir", output_dir
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception as e:
                console.print(f"[red]⚠️ media-sorter exception: {e}[/red]")
        console.print("[bold green]🎯 All processing and archiving completed.[/bold green]")


# ==============================================================================
# 7. Execution Hub
# ==============================================================================

def main():
    args = parse_arguments()

    # System dependency scan
    has_exiftool, has_oxipng, has_sorter = check_system_dependencies(args.skip_post)

    # Initialize filesystem
    os.makedirs(args.input, exist_ok=True)
    os.makedirs(args.output, exist_ok=True)

    model_path = resolve_model_path(args.model)
    device, device_name, use_gpu = detect_device()

    # Print Dashboard
    print_dashboard(args, device_name, use_gpu, has_exiftool, has_oxipng, has_sorter, model_path)

    # Load Neural Network
    model = load_sr_model(model_path, device)

    # Load Image Assets
    images = get_input_images(args.input)
    if not images:
        console.print(Panel(f"[yellow]⚠️  No supported image assets found in directory: {args.input}[/yellow]", title="[bold yellow]Notice[/bold yellow]", border_style="yellow"))
        return

    native_scale = getattr(model.architecture, "scale", 4)

    # Run processing loop
    for idx, img_path in enumerate(images, 1):
        process_single_image(
            img_path, idx, len(images), model, device, args, 
            native_scale, has_exiftool, has_oxipng
        )

    # Consolidate directory
    finalize_assets(args.output, args.skip_post, has_sorter, args.drun)


if __name__ == '__main__':
    main()
