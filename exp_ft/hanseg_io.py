#!/usr/bin/env python3
"""
hanseg_io.py -- shared helpers for the VoxTell HaN-Seg experiments
(prompt files, VoxTell predictor with the low-memory settings, error log,
CSV and image I/O). Used by exp_ensemble_hanseg.py.
"""

import csv
import gc
import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # Apple GPU: unsupported ops run on CPU

import numpy as np
import SimpleITK as sitk

SCRIPT_DIR = Path(__file__).resolve().parent
VOXTELL_PATH = os.environ.get("VOXTELL_PATH", "")   # optional: site-packages folder of a separate VoxTell installation


def resolve_path(path):
    """Relative paths are looked up in the current folder, then next to this script."""
    p = Path(path).expanduser()
    if p.is_absolute() or p.exists():
        return p.resolve()
    q = SCRIPT_DIR / p
    if q.exists():
        return q.resolve()
    sys.exit(f"file not found: {path} (looked in {Path.cwd()} and {SCRIPT_DIR})")


def load_level_prompts(path, levels=None):
    """-> (meta, levels, {structure: {level: prompt}})."""
    path = resolve_path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("prompts", data)
    meta = {k: v for k, v in data.items() if k != "prompts"}
    meta.setdefault("code", path.stem.split("_")[0].upper())
    first = next(iter(raw.values()))
    if not isinstance(first, dict):
        sys.exit(f"{path} has one prompt per structure; N2 needs levels "
                 f'({{"Parotid_L": {{"C1": ..., "C2": ...}}}})')
    file_levels = meta.get("levels") or list(first)
    use = [l.strip() for l in levels.split(",")] if levels else file_levels
    out = {}
    for s, v in raw.items():
        miss = [l for l in use if l not in v]
        if miss:
            sys.exit(f"{path}: structure {s} has no level(s) {miss}")
        out[s] = {l: str(v[l]) for l in use}
    meta["levels_used"] = use
    return meta, use, out


def parse_case_selection(text):
    t = (text or "").strip().lower()
    if t == "all":
        return None
    if t in ("", "none", "no"):
        return set()
    return {c.strip() for c in text.split(",") if c.strip()}


# =============================================================================
# VoxTell
# =============================================================================

def clear_vram():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except ImportError:
        pass
    if sys.platform.startswith("linux"):           # give freed memory back to the OS
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:  # noqa: BLE001
            pass


def pick_device(name="auto"):
    """auto: CUDA if available, else Apple GPU (MPS) if available, else CPU."""
    import torch
    name = (name or "auto").lower()
    has_mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else ("mps" if has_mps else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        sys.exit("--device cuda requested but CUDA is not available")
    if name == "mps" and not has_mps:
        sys.exit("--device mps requested but the Apple GPU (MPS) is not available")
    return torch.device(name)


def make_predictor(device="auto"):
    import torch
    torch.backends.cudnn.enabled = True          # must stay on: off -> 11 GB conv3d OOM
    torch.backends.cudnn.benchmark = False
    if os.path.isdir(VOXTELL_PATH) and VOXTELL_PATH not in sys.path:
        sys.path.insert(0, VOXTELL_PATH)
    from voxtell.inference.predictor import VoxTellPredictor

    device = pick_device(device)
    print(f"--> VoxTellPredictor on {device} (low-VRAM settings)", flush=True)
    p = VoxTellPredictor(device=device)
    if hasattr(p, "tile_step_size"):
        p.tile_step_size = 0.5
    if hasattr(p, "perform_everything_on_device"):
        p.perform_everything_on_device = False   # network on GPU, big buffers in RAM

    original = getattr(p, "_compute_text_embeddings", None)
    if original is not None:                     # text encoder on CPU
        def patched(prompts):
            if getattr(p, "text_backbone", None) is not None:
                p.text_backbone = p.text_backbone.to("cpu")
            target = p.device
            p.device = torch.device("cpu")
            try:
                emb = original(prompts)
            finally:
                p.device = target
                if getattr(p, "text_backbone", None) is not None:
                    p.text_backbone = p.text_backbone.to("cpu")
            return emb.to(target)
        p._compute_text_embeddings = patched
        print("--> text encoder runs on CPU", flush=True)
    return p


def ram_info():
    try:
        rss = avail = None
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1e6
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) / 1e6
        return f"process {rss:.1f} GB, free {avail:.1f} GB"
    except Exception:  # noqa: BLE001
        return "n/a"


def prepare_text_embeddings(p, prompt_list, cache_path):
    """Embed every prompt once, save them, unload the ~16 GB text model
    (otherwise it stays in RAM and the run gets killed for lack of memory)."""
    want = sorted({x.lower() for x in prompt_list})       # VoxTell lowercases prompts
    if p.embedding_bank is None:
        p.embedding_bank = {}
    if cache_path.exists():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        for k, v in saved.items():
            p.embedding_bank.setdefault(k, np.asarray(v, dtype=np.float16))
    missing = [x for x in want if x not in p.embedding_bank]
    if missing:
        print(f"--> embedding {len(missing)} prompts not in VoxTell's bank "
              f"(loads the text model once, RAM before: {ram_info()})", flush=True)
        p.embed_text_prompts(missing)
    else:
        print("--> all prompt embeddings available, text model not needed", flush=True)
    cache_path.write_text(json.dumps(
        {k: np.asarray(p.embedding_bank[k], dtype=np.float32).round(6).tolist() for k in want},
        ensure_ascii=False), encoding="utf-8")
    if getattr(p, "text_backbone", None) is not None:
        p.text_backbone = None
        p.tokenizer = None
        gc.collect()
        clear_vram()
        print(f"--> text model unloaded (RAM now: {ram_info()})", flush=True)
    still = [x for x in want if x not in p.embedding_bank]
    if still:
        raise RuntimeError(f"could not embed prompts: {still}")


def voxtell_version():
    try:
        from importlib.metadata import version
        return version("voxtell")
    except Exception:  # noqa: BLE001
        return "unknown"


# =============================================================================
# I/O helpers
# =============================================================================

def save_mask_nrrd(img, path):
    m = sitk.Cast(img > 0.5, sitk.sitkUInt8)
    m.CopyInformation(img)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(m, str(path), useCompression=True)


def to_reference(img, ref, interp, default):
    r = sitk.ResampleImageFilter()
    r.SetReferenceImage(ref)
    r.SetInterpolator(interp)
    r.SetDefaultPixelValue(default)
    return r.Execute(img)


def geom_key(img):
    return (img.GetSize(), img.GetSpacing(), img.GetOrigin(), img.GetDirection())


def write_rows(path, rows):
    if not rows:
        return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")    # unique: parallel jobs may write the same file
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def read_rows(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class ErrorLog:
    """Every error goes to errors.csv (one line, written immediately) and to
    errors.log (with the traceback). The run carries on."""

    def __init__(self, out):
        self.csv = out / "errors.csv"
        self.log = out / "errors.log"
        self.n = 0

    def add(self, case, structure, level, stage, exc):
        """level: prompt level, member (e.g. EN:C2) or ensemble combo; may be empty."""
        self.n += 1
        new = not self.csv.exists()
        with open(self.csv, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["time", "case", "structure", "item", "stage", "error"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), case, structure, level,
                        stage, f"{type(exc).__name__}: {str(exc)[-400:]}"])
        with open(self.log, "a", encoding="utf-8") as fh:
            fh.write(f"\n===== {datetime.now().isoformat(timespec='seconds')}  {case}  "
                     f"{structure}  {level}  [{stage}] =====\n")
            fh.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
        print(f"  [{structure} {level}] ERROR at {stage}: {type(exc).__name__}: "
              f"{str(exc)[-200:]}  (logged to errors.csv)", flush=True)


def check_writable(d):
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe = d / ".write_test"
        probe.write_text("ok")
        probe.unlink()
    except OSError as e:
        sys.exit(f"Cannot write to {d}: {e}\nRun as root (sudo -i) or choose another --out.")


def find_case_dir(root, case):
    for d in (root / case, root / "set_1" / case):
        if d.is_dir():
            return d
    return None
