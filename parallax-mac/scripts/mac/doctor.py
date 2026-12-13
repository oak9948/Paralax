"""Check that this machine can run the pipeline, and time each model on it.

    .venv/bin/python scripts/mac/doctor.py            # all checks
    .venv/bin/python scripts/mac/doctor.py --quick    # skip the model timings

Made for Apple Silicon Macs, but runs anywhere: it reports the device the app
will pick (web/devices.py) and loads each model there. Prints PASS / WARN /
FAIL per check and exits non-zero on any FAIL.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

results: list[tuple[str, str, str]] = []


def report(status: str, name: str, detail: str = "") -> None:
    results.append((status, name, detail))
    print(f"  {status:<4} {name}" + (f": {detail}" if detail else ""), flush=True)


def check(name: str):
    def deco(fn):
        def run(*a, **k):
            t0 = time.perf_counter()
            try:
                detail = fn(*a, **k)
            except Exception as e:  # report and keep going
                report("FAIL", name, f"{type(e).__name__}: {str(e)[:240]}")
                return
            if isinstance(detail, tuple):
                report(detail[0], name, detail[1])
            else:
                report("PASS", name, f"{detail or ''} ({time.perf_counter() - t0:.1f}s)".strip())
        return run
    return deco


def is_lfs_pointer(p: Path) -> bool:
    return p.exists() and p.stat().st_size < 2000


@check("system")
def c_system():
    mem = ""
    if sys.platform == "darwin":
        b = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip())
        mem = f", {b / 2**30:.0f} GB memory"
        if b < 23 * 2**30:
            return "WARN", (f"{platform.machine()} macOS {platform.mac_ver()[0]}{mem}: 16 GB runs the "
                            "app with the hosted reader; the local reader needs 24 GB+")
    return f"{platform.system()} {platform.machine()} python {platform.python_version()}{mem}"


@check("command-line tools")
def c_tools():
    missing = [t for t in ("ffmpeg", "tesseract", "deno", "git-lfs") if not shutil.which(t)
               and not (t == "deno" and Path("~/.deno/bin/deno").expanduser().exists())]
    if missing:
        return "FAIL", "missing " + ", ".join(missing) + " (brew install " + " ".join(missing) + ")"
    return "ffmpeg, tesseract, deno, git-lfs"


@check("torch device")
def c_device():
    import torch
    from web.devices import best_device
    dev = best_device()
    x = torch.randn(2048, 2048, device=dev)
    t0 = time.perf_counter()
    for _ in range(10):
        y = x @ x
    float(y[0, 0])  # sync
    tflops = 10 * 2 * 2048 ** 3 / (time.perf_counter() - t0) / 1e12
    if dev == "cpu":
        return "WARN", f"cpu ({tflops:.2f} TFLOPS fp32): no GPU found, every model runs on the CPU"
    return f"{dev}, torch {torch.__version__}, {tflops:.1f} TFLOPS fp32 matmul"


@check("repo model weights (Git LFS)")
def c_weights():
    need = [
        "runs/train/det_v5_yolo26l_1280/weights/best.pt",
        "runs/train/det_v5_rtdetrl_1024/weights/best.pt",
        "data/teacher/models/s1_digits.pt",
        "data/teacher/models/s4_embedder.pt",
    ]
    bad = [p for p in need if not Path(p).exists() or is_lfs_pointer(Path(p))]
    if bad:
        return "FAIL", "missing or LFS pointer: " + ", ".join(bad) + " (git lfs pull)"
    return f"{len(need)} files"


@check("SAM 2.1 checkpoint")
def c_sam2_ckpt():
    size = os.environ.get("SAM2_MODEL_SIZE", "small")
    p = Path(f"checkpoints/sam2.1_hiera_{size}.pt")
    if not p.exists():
        return "FAIL", f"{p} missing (scripts/mac/install.sh): tracking would fall back to Kalman"
    return f"{p} ({p.stat().st_size / 1e6:.0f} MB)"


@check(".env keys")
def c_env():
    from dotenv import dotenv_values
    env = dotenv_values(".env") if Path(".env").exists() else {}
    if not env:
        return "FAIL", "no .env (cp .env.example .env)"
    if not env.get("TBA_API_KEY") or "your-tba" in env.get("TBA_API_KEY", ""):
        return "FAIL", "TBA_API_KEY not set"
    local_reader = (ROOT / ".venv-gemma4/bin/python").exists()
    jev = (env.get("JEV_TYPESAFE_API_TOKEN") or "").strip(". ")
    if not local_reader and not jev:
        return "WARN", "no local reader and no JEV_TYPESAFE_API_TOKEN: robots will stay unnamed"
    return "TBA key set; reader: " + ("local FRC Judge" if local_reader else "hosted Jev")


def _frame():
    import numpy as np
    vids = sorted(Path("data").rglob("*.mp4"))[:1]
    if vids:
        import cv2
        cap = cv2.VideoCapture(str(vids[0]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 300)
        ok, img = cap.read()
        cap.release()
        if ok:
            return img
    return (np.random.default_rng(0).integers(0, 255, (720, 1280, 3))).astype("uint8")


@check("YOLO detector (det_v5 main view)")
def c_yolo():
    from ultralytics import YOLO
    from web.devices import patch_ultralytics_default_device, yolo_device
    patch_ultralytics_default_device()
    m = YOLO("runs/train/det_v5_yolo26l_1280/weights/best.pt")
    img = _frame()
    m(img, imgsz=1280, verbose=False)  # warm-up
    t0 = time.perf_counter()
    for _ in range(5):
        m(img, imgsz=1280, verbose=False)
    ms = (time.perf_counter() - t0) / 5 * 1000
    return f"{ms:.0f} ms/frame at 1280 on {yolo_device()}"


@check("digit reader + robot embedder")
def c_students():
    import numpy as np
    from web.students.s4_embedder import S4Embedder
    from web.students.digit_reader import DigitReader
    crop = np.random.default_rng(1).integers(0, 255, (64, 160, 3)).astype("uint8")
    e = S4Embedder()
    v = e.embed([crop] * 8) if hasattr(e, "embed") else None
    r = DigitReader()
    r.read([crop] * 2, [{"red": ["1", "2", "3"], "blue": ["4", "5", "6"]}] * 2, [None] * 2)
    return f"embedder on {e.device}" + (f" -> {tuple(v.shape)}" if v is not None else "") + f"; digits on {r.device}"


@check("SAM 2.1 tracker build")
def c_sam2():
    from sam2.build_sam import build_sam2_video_predictor
    from web.devices import best_device
    size = os.environ.get("SAM2_MODEL_SIZE", "small")
    cfg = {"tiny": "t", "small": "s", "base_plus": "b+", "large": "l"}[size]
    p = build_sam2_video_predictor(f"configs/sam2.1/sam2.1_hiera_{cfg}.yaml",
                                   f"checkpoints/sam2.1_hiera_{size}.pt", device=best_device())
    import torch
    x = torch.randn(1, 3, 1024, 1024, device=best_device())
    with torch.inference_mode():
        p.forward_image(x)  # warm-up
        t0 = time.perf_counter()
        for _ in range(3):
            out = p.forward_image(x)
        float(out["vision_features"].flatten()[0])
    ms = (time.perf_counter() - t0) / 3 * 1000
    return f"{size} on {best_device()}: image encoder {ms:.0f} ms/frame"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip the model loads and timings")
    args = ap.parse_args()
    print(f"FRC vision scorer doctor ({ROOT})")
    c_system()
    c_tools()
    c_device()
    c_weights()
    c_sam2_ckpt()
    c_env()
    if not args.quick:
        c_yolo()
        c_students()
        c_sam2()
    n_fail = sum(1 for s, _, _ in results if s == "FAIL")
    n_warn = sum(1 for s, _, _ in results if s == "WARN")
    print(f"\n{len(results) - n_fail - n_warn} passed, {n_warn} warnings, {n_fail} failed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
