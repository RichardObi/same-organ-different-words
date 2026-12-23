"""
ft_train.py -- the LoRA training loop for VoxTell.

Only the adapters train. During training the image encoder runs without autograd
(no adapters there), the image decoder is recomputed in the backward pass
(gradient checkpointing: it runs once per prompt at 192^3), and the frozen image
path stays in eval mode while the prompt decoder is in train mode, so VoxTell's
own dropout (p = 0.1) regularises the adapted layers.

Loss (VoxTell's objective): BCE over all prompt channels + soft Dice over the
channels whose target is not empty, at 5 deep-supervision scales with weights
1, 1/2, 1/4, 1/8, 1/16 (normalised to sum 1).
"""

import contextlib
import math
import time
from pathlib import Path

import numpy as np

import ft_common as FC
import voxtell_lora as VL


# =============================================================================
# loss
# =============================================================================

def seg_loss(logits, tgt, smooth=1e-5):
    """logits, tgt: (B, N, ...). BCE (all channels) + 1 - soft Dice (non-empty channels)."""
    import torch
    import torch.nn.functional as F
    logits = logits.float()
    t = tgt.float()
    bce = F.binary_cross_entropy_with_logits(logits, t)
    p = torch.sigmoid(logits)
    dims = tuple(range(2, logits.dim()))
    inter = (p * t).sum(dims)
    den = p.sum(dims) + t.sum(dims)
    dice = (2 * inter + smooth) / (den + smooth)              # (B, N)
    has = t.sum(dims) > 0
    dice_loss = (1 - dice[has]).mean() if has.any() else logits.new_zeros(())
    return bce + dice_loss


def downsample_target(tgt, size):
    import torch.nn.functional as F
    if tuple(tgt.shape[2:]) == tuple(size):
        return tgt
    f = [a // b for a, b in zip(tgt.shape[2:], size)]
    if any(a != b * k for a, b, k in zip(tgt.shape[2:], size, f)):
        raise ValueError(f"target {tuple(tgt.shape[2:])} is not a multiple of output {tuple(size)}")
    return (F.avg_pool3d(tgt.float(), kernel_size=f, stride=f) >= 0.5).to(tgt.dtype)


def ds_weights(n):
    w = np.array([1.0 / (2 ** i) for i in range(n)])
    return w / w.sum()


def ds_loss(outs, tgt):
    if not isinstance(outs, (list, tuple)):
        return seg_loss(outs, tgt)
    w = ds_weights(len(outs))
    return sum(float(wi) * seg_loss(o, downsample_target(tgt, o.shape[2:])) for wi, o in zip(w, outs))


# =============================================================================
# schedule, precision, wrappers
# =============================================================================

def lr_at(it, total, base, warmup, schedule="cosine"):
    """Linear warm-up from base/warmup to base over `warmup` iterations, then cosine
    (or poly 0.9) decay to 0 at `total`."""
    if warmup > 0 and it < warmup:
        return base * (it + 1) / warmup
    frac = (it - warmup) / max(1, total - warmup)
    frac = min(max(frac, 0.0), 1.0)
    if schedule == "cosine":
        return base * 0.5 * (1 + math.cos(math.pi * frac))
    if schedule == "poly":
        return base * (1 - frac) ** 0.9
    if schedule == "constant":
        return base
    raise ValueError(f"unknown schedule {schedule}")


def amp_dtype(device, amp):
    import torch
    if device.type != "cuda" or amp == "off":
        return None
    if amp == "bf16" or (amp == "auto" and torch.cuda.is_bf16_supported()):
        return torch.bfloat16
    return torch.float16


def autocast(device, dtype):
    import torch
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device.type, dtype=dtype)


class Wrapped:
    """Temporarily replace module.forward (no-grad encoder, gradient checkpointing)."""

    def __init__(self):
        self.items = []

    def wrap(self, module, factory):
        module.forward = factory(module.forward)
        self.items.append(module)

    def restore(self):
        for m in self.items:
            m.__dict__.pop("forward", None)
        self.items = []


def setup_wrappers(model, lora_cfg, grad_ckpt):
    import torch
    from torch.utils.checkpoint import checkpoint
    W = Wrapped()
    if "image_encoder" not in lora_cfg["modules"]:
        def nograd(orig):
            def f(*a, **k):
                with torch.no_grad():
                    return orig(*a, **k)
            return f
        W.wrap(model.encoder, nograd)
    if grad_ckpt:
        def ckpt(orig):
            def f(*a, **k):
                if torch.is_grad_enabled():
                    return checkpoint(orig, *a, use_reentrant=False, **k)
                return orig(*a, **k)
            return f
        W.wrap(model.decoder, ckpt)
    return W


def set_deep_supervision(model, on):
    model.deep_supervision = bool(on)
    model.decoder.deep_supervision = bool(on)


def set_train_mode(model):
    """Frozen image path in eval mode, prompt decoder in train mode (dropout)."""
    model.eval()
    model.transformer_decoder.train()


def adapter_hash(state):
    import hashlib
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


# =============================================================================
# validation (fixed patches from the inner-validation patients)
# =============================================================================

def make_val_specs(sampler, n, seed):
    rng = np.random.default_rng(seed)
    return [sampler.sample_spec(rng, augment=False) for _ in range(n)]


def validate(model, sampler, specs, emb_table, device, dtype):
    """Dice of every positive prompt, false-positive rate of negative / empty prompts,
    BCE+Dice loss at full resolution. No augmentation, dropout off."""
    import torch
    if not specs:
        return {}
    was_ds = model.deep_supervision
    set_deep_supervision(model, False)
    model.eval()
    losses, dices, fps = [], [], []
    by_lang = {}
    with torch.no_grad():
        for spec in specs:
            img, idx, tgt = sampler.render(spec, None, augment=False)
            x = torch.from_numpy(img)[None].to(device)
            e = emb_table[torch.from_numpy(idx).to(device)][None]
            t = torch.from_numpy(tgt)[None].to(device)
            with autocast(device, dtype):
                out = model(x, e)
            losses.append(float(seg_loss(out, t)))
            pred = (out.float() > 0)[0]
            for k in range(pred.shape[0]):
                g = t[0, k].bool()
                if g.any():
                    d = float(2 * (pred[k] & g).sum() / (pred[k].sum() + g.sum()))
                    dices.append(d)
                    by_lang.setdefault(spec["languages"][k], []).append(d)
                else:
                    fps.append(float(pred[k].any()))
    set_deep_supervision(model, was_ds)
    res = dict(val_loss=float(np.mean(losses)),
               val_dice=float(np.mean(dices)) if dices else float("nan"),
               val_neg_fp=float(np.mean(fps)) if fps else float("nan"), val_n_pos=len(dices))
    for lang, v in sorted(by_lang.items()):
        res[f"val_dice_{lang}"] = float(np.mean(v))
    return res


# =============================================================================
# training
# =============================================================================

def train(model, targets, lora_cfg, sampler, val_sampler, emb_table, device, out, *, iterations,
          batch_size, accumulate, lr, warmup, schedule, weight_decay, grad_clip, val_every,
          n_val_patches, log_every, deep_supervision, amp, grad_checkpoint, workers, seed,
          resume=True, dry_run=0, errlog=None, val_seed=12345):
    """Train the adapters. Writes train_log.csv, adapter_best.pt, adapter_final.pt,
    adapter_latest.pt and checkpoint_latest.pt (for resuming) into `out`.
    Returns 'done', 'dry' or 'finished-earlier'."""
    import torch
    import ft_data as FD
    out = Path(out)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("no trainable parameters")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    dtype = amp_dtype(device, amp)
    use_scaler = dtype == torch.float16
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    it, best, best_it = 0, -1.0, 0
    log_path = out / "train_log.csv"
    rows = []
    ck_path = out / "checkpoint_latest.pt"
    if (out / "adapter_final.pt").exists() and resume and not dry_run:
        FC.log("training finished earlier (adapter_final.pt exists)")
        return "finished-earlier"
    if resume and ck_path.exists() and not dry_run:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        if ck["lora_config"] != lora_cfg:
            raise RuntimeError("--resume: LoRA config differs from the checkpoint; use a new run folder")
        VL.load_lora_state(targets, ck["lora"], model, ck.get("extra"))
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        it, best, best_it = ck["it"], ck["best"], ck.get("best_it", 0)
        rows = FC.read_rows(log_path)
        rows = [r for r in rows if int(float(r.get("iter", 0))) <= it]
        FC.log(f"resumed at iteration {it} (best val Dice {best:.4f} at {best_it})")

    val_specs = make_val_specs(val_sampler, n_val_patches, val_seed) if val_sampler else []
    wr = setup_wrappers(model, lora_cfg, grad_checkpoint)
    try:
        set_deep_supervision(model, deep_supervision)
        if it == 0 and not rows and val_specs and not dry_run:
            v = validate(model, val_sampler, val_specs, emb_table, device, dtype)
            rows.append(dict(iter=0, kind="val", lr=0.0, **v))
            FC.write_rows(log_path, rows)
            FC.log(f"before training: val Dice {v['val_dice']:.4f}, negative FP {v['val_neg_fp']:.3f}, "
                   f"val loss {v['val_loss']:.4f}")
        loader = FD.make_loader(sampler, batch_size, workers, seed=seed * 100003 + it)
        batches = iter(loader)
        set_train_mode(model)
        t0, tl, n_oom, losses = time.time(), time.time(), 0, []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        while it < iterations:
            cur_lr = lr_at(it, iterations, lr, warmup, schedule)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            try:
                total = 0.0
                for _ in range(accumulate):
                    img, idx, tgt = next(batches)
                    img = img.to(device, non_blocking=True)
                    tgt = tgt.to(device, non_blocking=True)
                    emb = emb_table[idx.to(device)]
                    with autocast(device, dtype):
                        outs = model(img, emb)
                    loss = ds_loss(outs, tgt) / accumulate
                    scaler.scale(loss).backward()
                    total += float(loss.detach())
                if grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, grad_clip)
                scaler.step(opt)
                scaler.update()
                if math.isfinite(total):
                    losses.append(total)
                n_oom = 0
            except torch.cuda.OutOfMemoryError as e:
                n_oom += 1
                opt.zero_grad(set_to_none=True)
                if errlog:
                    errlog.add("", "", f"iteration {it}", "train-OOM", e)
                FC.clear_vram()
                if n_oom >= 5:
                    raise RuntimeError("5 out-of-memory errors in a row: use --batch-size 1 --accumulate 2")
            it += 1
            if dry_run and it >= dry_run:
                peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else float("nan")
                FC.log(f"dry run: {it} iterations, {(time.time() - t0) / it:.2f} s/it, GPU peak "
                       f"{peak:.2f} GB, last loss {losses[-1] if losses else float('nan'):.4f}")
                return "dry"
            if it % log_every == 0 or it == iterations:
                sec = (time.time() - tl) / max(1, len(losses))
                peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else ""
                rows.append(dict(iter=it, kind="train", lr=cur_lr,
                                 train_loss=float(np.mean(losses)) if losses else "",
                                 sec_per_it=round(sec, 3), gpu_peak_gb=peak))
                FC.log(f"it {it}/{iterations}  loss {rows[-1]['train_loss'] if losses else float('nan'):.4f}"
                       f"  lr {cur_lr:.2e}  {sec:.2f} s/it")
                losses, tl = [], time.time()
                FC.write_rows(log_path, rows)
            if (it % val_every == 0 or it == iterations) and val_specs:
                v = validate(model, val_sampler, val_specs, emb_table, device, dtype)
                set_train_mode(model)
                rows.append(dict(iter=it, kind="val", lr=cur_lr, **v))
                FC.write_rows(log_path, rows)
                meta = dict(iter=it, val=v)
                if v["val_dice"] > best:
                    best, best_it = v["val_dice"], it
                    VL.save_adapter(out / "adapter_best.pt", targets, lora_cfg, model, meta)
                VL.save_adapter(out / "adapter_latest.pt", targets, lora_cfg, model, meta)
                tmp = out / "checkpoint_latest.tmp"
                torch.save(dict(lora_config=lora_cfg, lora=VL.lora_state(targets),
                                extra=VL.extra_trainable_state(model), opt=opt.state_dict(),
                                scaler=scaler.state_dict(), it=it, best=best, best_it=best_it), tmp)
                tmp.replace(ck_path)
                FC.log(f"it {it}: val Dice {v['val_dice']:.4f} "
                       + " ".join(f"{k[9:]} {v[k]:.4f}" for k in v if k.startswith("val_dice_"))
                       + f"  negative FP {v['val_neg_fp']:.3f}  (best {best:.4f} at {best_it})")
        VL.save_adapter(out / "adapter_final.pt", targets, lora_cfg, model,
                        dict(iter=it, best_iter=best_it, best_val_dice=best))
        if not val_specs:                       # no validation: the final adapter is the best one
            VL.save_adapter(out / "adapter_best.pt", targets, lora_cfg, model, dict(iter=it))
    finally:
        wr.restore()
        set_deep_supervision(model, False)
        model.eval()
    return "done"
