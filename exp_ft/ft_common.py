"""
ft_common.py -- small shared helpers: logging, VoxTell predictor, text embeddings,
JSON/CSV I/O. The predictor uses the benchmark's settings (hanseg_io.make_predictor:
tile step 0.5, logits buffer in RAM, text encoder on CPU).
"""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import hanseg_io as HIO

write_rows = HIO.write_rows
read_rows = HIO.read_rows
ErrorLog = HIO.ErrorLog
check_writable = HIO.check_writable
clear_vram = HIO.clear_vram


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import os
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")      # unique: parallel jobs share some files
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path, n=16):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def make_predictor(device="auto", model_dir=None):
    import os
    if model_dir:
        os.environ["VOXTELL_MODEL"] = str(Path(model_dir).expanduser())
    return HIO.make_predictor(device)


def prepare_embeddings(predictor, texts, cache_path, extra_caches=()):
    """Make sure every prompt text has an embedding in predictor.embedding_bank.

    Order of sources: VoxTell's own bank, then the JSON caches (this run's cache, then
    e.g. the benchmark runs' text_embeddings.json, so the zero-shot predictions use
    the very same vectors). Only prompts found nowhere are embedded with the Qwen
    text model (once, on CPU), which is then unloaded. Writes all wanted vectors to
    cache_path."""
    want = sorted({t.lower() for t in texts})
    if predictor.embedding_bank is None:
        predictor.embedding_bank = {}
    bank = predictor.embedding_bank
    for src in [cache_path, *extra_caches]:
        if src and Path(src).exists():
            saved = json.loads(Path(src).read_text(encoding="utf-8"))
            for k, v in saved.items():
                bank.setdefault(k.lower(), np.asarray(v, dtype=np.float16))
    missing = [t for t in want if t not in bank]
    if missing:
        log(f"embedding {len(missing)} prompts with the text model (once; RAM: {HIO.ram_info()})")
        predictor.embed_text_prompts(missing)
    still = [t for t in want if t not in bank]
    if still:
        raise RuntimeError(f"could not embed prompts: {still}")
    out = {k: np.asarray(bank[k], dtype=np.float32).round(6).tolist() for k in want}
    if cache_path:
        old = read_json(cache_path, {}) or {}
        old.update(out)
        write_json(cache_path, old)
    if getattr(predictor, "text_backbone", None) is not None:
        predictor.text_backbone = None
        predictor.tokenizer = None
        clear_vram()
    return want


def embedding_table(predictor, texts, device):
    """-> (prompt_index {lowercase text: row}, table (K, D) float32 tensor on device)."""
    import torch
    keys = sorted({t.lower() for t in texts})
    index = {k: i for i, k in enumerate(keys)}
    table = torch.stack([torch.as_tensor(np.asarray(predictor.embedding_bank[k], np.float32))
                         for k in keys]).to(device)
    return index, table


def text_embedding(predictor, prompts):
    """(1, N, D) float32 tensor on the predictor's device, exactly as VoxTell builds it."""
    import torch
    vecs = [torch.as_tensor(np.asarray(predictor.embedding_bank[p.lower()], np.float32)) for p in prompts]
    return torch.stack(vecs).view(1, len(prompts), -1).to(predictor.device)


def die(msg):
    sys.exit(f"ERROR: {msg}")
