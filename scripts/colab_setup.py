"""One-shot Colab environment setup for the VL-JEPA@Scale-Down project.

Run from the repo root inside Colab:

    !python scripts/colab_setup.py --mount-drive

Behavior:
  * prints GPU / torch / CUDA diagnostics
  * idempotently installs missing pip deps
  * optionally mounts Google Drive (interactive) and creates the runtime
    directory tree under <DRIVE>/vl-jepa-repro-runtime
  * creates a local runtime tree under ./runtime when Drive is not used
  * prints the session summary + next steps
"""

import argparse
import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SUBDIRS = ("checkpoints", "shards", "logs", "outputs")

PIP_DEPS = (
    "torch>=2.1",
    "torchvision>=0.16",
    "transformers>=4.40",
    "datasets>=2.18",
    "accelerate",
    "timm>=1.0",
    "einops",
    "numpy",
    "pillow",
    "tqdm",
    "pyyaml",
    "gradio",
    "scipy",
    "nltk",
    "pycocotools",
    "decord",
    "braceexpand",
    "iopath",
)


def _run(cmd, cwd=None):
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return result.stdout, result.stderr, result.returncode


def diagnose_gpu():
    print("=" * 70)
    print("ENVIRONMENT DIAGNOSTICS")
    print("=" * 70)
    try:
        import torch

        print(f"torch            : {torch.__version__}")
        print(f"cuda available   : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"cuda version     : {torch.version.cuda}")
            print(f"device           : {torch.cuda.get_device_name(0)}")
            print(f"vram total       : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    except ImportError:
        print("torch not installed (will be installed below)")
    try:
        out, _, _ = _run(["nvidia-smi"])
        print(out)
    except Exception:
        print("nvidia-smi unavailable")


def install_deps():
    print("=" * 70)
    print("INSTALLING PIP DEPENDENCIES")
    print("=" * 70)
    missing = []
    for req in PIP_DEPS:
        pkg = req.split(">=")[0].split("==")[0].strip().lower()
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            missing.append(req)
    if not missing:
        print("All required packages already present.")
        return
    print(f"Installing: {missing}")
    out, err, code = _run([sys.executable, "-m", "pip", "install", "-q", *missing])
    print(out)
    if err:
        print(err)
    print(f"pip exit code: {code}")


def make_runtime_tree(base: Path) -> Path:
    base = base.resolve()
    for sub in RUNTIME_SUBDIRS:
        (base / sub).mkdir(parents=True, exist_ok=True)
    return base


def mount_drive():
    print("=" * 70)
    print("MOUNTING GOOGLE DRIVE")
    print("=" * 70)
    try:
        from google.colab import drive

        drive.mount("/content/drive")
        return Path("/content/drive/MyDrive")
    except ImportError:
        print("Not running in Colab; using local ./runtime instead.")
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mount-drive", action="store_true", help="interactively mount Drive")
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "third_party" / "vjepa2"))

    diagnose_gpu()
    install_deps()

    drive_base = mount_drive() if args.mount_drive else None
    runtime_base = (drive_base / "vl-jepa-repro-runtime") if drive_base else (REPO_ROOT / "runtime")
    runtime_base = make_runtime_tree(runtime_base)

    print("=" * 70)
    print("SESSION SUMMARY")
    print("=" * 70)
    print(f"repo root     : {REPO_ROOT}")
    print(f"runtime root  : {runtime_base}")
    print(textwrap.dedent(
        f"""\
        next steps
          * Data:   python scripts/build_shards.py --dataset flickr30k --out {runtime_base / 'shards' / 'train'} --max-images 15000
          * Train:  python vljepa/train.py --config configs/train_vljepa_small.yaml
          * Demo:   open notebooks/01_demo.ipynb
        """
    ))


if __name__ == "__main__":
    main()
