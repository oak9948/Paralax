#!/bin/bash
# One-shot setup on an Apple Silicon Mac (M1-M4): Homebrew packages, the app's
# Python environment, model weights, and (optionally) the local bumper reader.
#
#   scripts/mac/install.sh              # auto: local reader only with >= 32 GB of memory
#   scripts/mac/install.sh --judge      # also set up the local Gemma 4 FRC Judge reader
#   scripts/mac/install.sh --no-judge   # hosted TypeSafe Jev reader only
#
# Safe to run again: each step skips what's already done.
# Then: fill in .env (TBA_API_KEY, and JEV_TYPESAFE_API_TOKEN if no local reader),
# and start with scripts/mac/start.sh. See docs/MAC.md.
set -euo pipefail

cd "$(dirname "$0")/../.."
ROOT="$(pwd)"
step() { printf '\n==> %s\n' "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

JUDGE=auto
for a in "$@"; do
  case "$a" in
    --judge) JUDGE=1 ;;
    --no-judge) JUDGE=0 ;;
    -h|--help) sed -n 2,12p "$0"; exit 0 ;;
    *) die "unknown option $a" ;;
  esac
done

[ "$(uname -s)" = "Darwin" ] || die "this script is for macOS; on Linux follow the README"
[ "$(uname -m)" = "arm64" ] || die "needs an Apple Silicon Mac (arm64); this one is $(uname -m)"

MEM_GB=$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))
CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon')"
echo "Mac: $CHIP, ${MEM_GB} GB memory, macOS $(sw_vers -productVersion)"
if [ "$JUDGE" = auto ]; then
  if [ "$MEM_GB" -ge 32 ]; then JUDGE=1; else JUDGE=0; fi
fi
if [ "$JUDGE" = 1 ] && [ "$MEM_GB" -lt 24 ]; then
  echo "WARNING: the local reader needs ~15 GB on its own; with ${MEM_GB} GB the Mac will swap hard."
fi

# ------------------------------------------------------------------ 1. Homebrew
step "Homebrew packages"
command -v brew >/dev/null 2>&1 || die "Homebrew is missing: install it from https://brew.sh, then rerun"
brew install git git-lfs ffmpeg tesseract uv deno
git lfs install >/dev/null

# ------------------------------------------------------------------ 2. LFS weights
step "Model weights in the repo (Git LFS)"
small=$(find runs/train data/teacher/models models -name '*.pt' -size -2k 2>/dev/null | head -1 || true)
if [ -n "$small" ]; then
  echo "LFS pointer files found (e.g. $small): pulling"
  git lfs pull
fi
for f in runs/train/det_v5_yolo26l_1280/weights/best.pt data/teacher/models/s1_digits.pt \
         data/teacher/models/s4_embedder.pt; do
  [ -f "$f" ] && [ "$(stat -f %z "$f")" -gt 1000000 ] || die "$f is missing or still an LFS pointer: run git lfs pull"
done
echo "ok"

# ------------------------------------------------------------------ 3. Python env
# Same pins as the cloud servers (deploy/runpod/requirements-runpod.txt), minus
# the CUDA wheel index and the +cu128 torch builds: on macOS the plain PyPI
# torch wheels carry the MPS (Metal) backend.
step "Python environment (.venv)"
REQ="deploy/runpod/requirements-runpod.txt"
MAC_REQ="$(mktemp -t frc-req-mac)"
grep -vE '^(--extra-index-url|torch==|torchvision==)' "$REQ" > "$MAC_REQ"
TORCH_PIN="$(grep -E '^torch==' "$REQ" | sed 's/+.*//')"
TV_PIN="$(grep -E '^torchvision==' "$REQ" | sed 's/+.*//')"
want_hash="$(cat "$REQ" deploy/runpod/requirements-runpod-git.txt | shasum -a 256 | cut -c1-16)"
have_hash="$(cat .venv/.frc-req-hash 2>/dev/null || true)"
[ -x .venv/bin/python ] || { uv venv --python 3.12 .venv; have_hash=""; }
if [ "$want_hash" != "$have_hash" ]; then
  uv pip install --python .venv/bin/python "$TORCH_PIN" "$TV_PIN"
  uv pip install --python .venv/bin/python \
    --override deploy/runpod/requirements-runpod-overrides.txt -r "$MAC_REQ"
  uv pip uninstall --python .venv/bin/python opencv-python || true
  uv pip install --python .venv/bin/python --reinstall --no-deps \
    "$(grep -E '^opencv-python-headless==' "$REQ")"
  SAM2_BUILD_CUDA=0 uv pip install --python .venv/bin/python --no-deps --no-build-isolation \
    -r deploy/runpod/requirements-runpod-git.txt
  uv pip install --python .venv/bin/python pytest
  echo "$want_hash" > .venv/.frc-req-hash
else
  echo "up to date"
fi
rm -f "$MAC_REQ"
.venv/bin/python - <<'PY'
import torch
print(f"torch {torch.__version__}: MPS available={torch.backends.mps.is_available()}")
if not torch.backends.mps.is_available():
    raise SystemExit("MPS (Metal) is not available: update macOS (14+) and rerun")
PY

# ------------------------------------------------------------------ 4. weights
# SAM 3 needs CUDA, so the Mac tracks with SAM 2.1 (public weights from Meta).
step "SAM 2.1 tracker weights"
mkdir -p checkpoints
for size in small tiny; do
  f="checkpoints/sam2.1_hiera_${size}.pt"
  if [ ! -s "$f" ]; then
    curl -fL --retry 3 -o "$f.part" \
      "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_${size}.pt" \
    || curl -fL --retry 3 -o "$f.part" \
      "https://huggingface.co/facebook/sam2.1-hiera-${size}/resolve/main/sam2.1_hiera_${size}.pt"
    mv "$f.part" "$f"
  fi
  echo "ok   $f ($(du -h "$f" | cut -f1))"
done

step "Other model downloads (DINOv3, EasyOCR, YOLO person model)"
.venv/bin/python - <<'PY' || echo "WARNING: a prefetch failed; the first job will retry it"
import timm, easyocr
from ultralytics import YOLO
timm.create_model("timm/vit_small_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0)
print("ok   DINOv3 ViT-S")
easyocr.Reader(["en"], gpu=False, verbose=False)
print("ok   EasyOCR en")
YOLO("yolo26n.pt")
print("ok   yolo26n.pt")
PY

# ------------------------------------------------------------------ 5. reader
if [ "$JUDGE" = 1 ]; then
  step "Local FRC Judge reader (.venv-gemma4, Gemma 4 E4B bf16 on MPS)"
  JREQ="deploy/runpod/requirements-gemma-judge.txt"
  J_MAC="$(mktemp -t frc-judge-mac)"
  # bitsandbytes (4-bit) is CUDA-only; the Mac runs the model in bf16.
  grep -vE '^(--extra-index-url|torch==|torchvision==|bitsandbytes)' "$JREQ" > "$J_MAC"
  [ -x .venv-gemma4/bin/python ] || uv venv --python 3.12 .venv-gemma4
  uv pip install --python .venv-gemma4/bin/python \
    "$(grep -E '^torch==' "$JREQ" | sed 's/+.*//')" "$(grep -E '^torchvision==' "$JREQ" | sed 's/+.*//')"
  uv pip install --python .venv-gemma4/bin/python -r "$J_MAC"
  rm -f "$J_MAC"
  .venv-gemma4/bin/python - <<'PY'
import os, sys
sys.path.insert(0, os.getcwd())
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(".env"))
from huggingface_hub import snapshot_download
from web.frc_judge.server import resolve_adapter_dir
m = os.environ.get("FRC_JUDGE_MODEL", "google/gemma-4-E4B-it")
print("ok   base model", m, "->", snapshot_download(m))
print("ok   LoRA adapter ->", resolve_adapter_dir(os.environ.get("FRC_JUDGE_ADAPTER") or None))
PY
else
  step "Reader: hosted TypeSafe Jev (local reader skipped; ${MEM_GB} GB memory, rerun with --judge to add it)"
fi

# ------------------------------------------------------------------ 6. .env
step ".env"
if [ ! -f .env ]; then
  cp .env.example .env
  echo "created .env from .env.example: fill in TBA_API_KEY"
fi
grep -qE '^TBA_API_KEY=.+' .env && ! grep -q 'your-tba-read-key' .env \
  || echo "TODO: set TBA_API_KEY in .env (https://www.thebluealliance.com/account)"
if [ ! -x .venv-gemma4/bin/python ]; then
  grep -qE '^JEV_TYPESAFE_API_TOKEN=[^.].+' .env \
    || echo "TODO: set JEV_TYPESAFE_API_TOKEN in .env (needed to read bumper numbers without the local reader)"
fi

step "Done"
echo "Start:  scripts/mac/start.sh      (http://localhost:8004)"
echo "Stop:   scripts/mac/stop.sh"
echo "Check:  .venv/bin/python scripts/mac/doctor.py"
