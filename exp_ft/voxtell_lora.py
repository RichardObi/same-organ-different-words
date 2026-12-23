#!/usr/bin/env python3
"""
voxtell_lora.py -- LoRA adapters for VoxTell (VoxTellModel, commit 8ef0332 / v0.1.2).

How LoRA is attached
--------------------
Every adapted weight W becomes  W + (alpha / r) * B @ A  through
torch.nn.utils.parametrize, with W reshaped to 2-D (rows = output channels,
cols = everything else). This is "weight-space" LoRA. It is used because

  * nn.MultiheadAttention reads `in_proj_weight` and `out_proj.weight`
    directly inside F.multi_head_attention_forward. Wrapping the module or
    replacing out_proj with a LoRA module would be silently ignored;
    parametrizing the weight tensor is not.
  * the same code then covers Linear, Conv3d and ConvTranspose3d, and
    merging is exact (remove_parametrizations(leave_parametrized=True)).

B starts at zero, so the adapted model is identical to VoxTell at step 0.

What can be adapted (names are the real module paths)
------------------------------------------------------
prompt_decoder  transformer_decoder.layers[i] (6 layers, d=2048, 8 heads)
                  attn : multihead_attn.in_proj_weight  (q/k/v blocks, choose with --attn-proj)
                         multihead_attn.out_proj.weight  ('o' in --attn-proj)
                  mlp  : linear1, linear2               (FFN 2048 -> 2048 -> 2048)
                  proj : project_text_embed.{0,2}, project_bottleneck_embed.{0,2},
                         project_to_decoder_channels.{k}.{0,2}  (not per layer)
                NOT self_attn: VoxTell builds the layers with normalize_before=True,
                which runs forward_pre(); forward_pre() never calls self_attn
                (100 M parameters that do not affect the output).
image_encoder   encoder.stem + encoder.stages[0..5]  (ResEnc-L, Conv3d only, no attention)
image_decoder   decoder.transpconvs[j] ('transp') and decoder.stages[j] convs ('conv'),
                j = 0 (deepest, 12^3 -> 24^3) ... 4 (full resolution, 192^3)
                NOT decoder.seg_layers: they only feed deep-supervision outputs and
                are never used for the inference output.
"""

import json
import math
import re

import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize

MODULES = ("prompt_decoder", "image_encoder", "image_decoder")
PD_TARGETS = ("attn", "mlp", "proj")
DEC_TARGETS = ("conv", "transp")


# =============================================================================
# the LoRA parametrization
# =============================================================================

class LoRADelta(nn.Module):
    """Parametrization W -> W + scale * delta, delta = B @ A per row block.

    blocks: list of (start, stop, active) row ranges of the 2-D weight. For
    the attention in_proj (rows q | k | v) each block gets its own A, B so q,
    k and v can be adapted independently; inactive blocks get no parameters.
    """

    def __init__(self, weight, rank, alpha, blocks=None):
        super().__init__()
        rows = weight.shape[0]
        cols = weight[0].numel()
        self.blocks = blocks or [(0, rows, True)]
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.enabled = True
        self.A = nn.ParameterList()
        self.B = nn.ParameterList()
        for s, e, active in self.blocks:
            if not active:
                continue
            a = torch.empty(self.rank, cols, dtype=torch.float32)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))          # as in the LoRA paper / peft
            self.A.append(nn.Parameter(a))
            self.B.append(nn.Parameter(torch.zeros(e - s, self.rank, dtype=torch.float32)))

    def delta(self, W):
        pieces, k = [], 0
        for s, e, active in self.blocks:
            if active:
                pieces.append(self.B[k] @ self.A[k])
                k += 1
            else:
                pieces.append(torch.zeros(e - s, W[0].numel(), dtype=self.A[0].dtype, device=W.device))
        d = pieces[0] if len(pieces) == 1 else torch.cat(pieces, 0)
        return (self.scale * d).reshape(W.shape)

    def forward(self, W):
        if not self.enabled:
            return W
        return W + self.delta(W).to(W.dtype)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# =============================================================================
# selection helpers
# =============================================================================

def parse_index_selection(text, n, what):
    """'all' | 'none' | 'last:N' | 'first:N' | '0,2,5' | '3-5'  ->  sorted list in range(n)."""
    t = (text or "all").strip().lower()
    if t == "all":
        return list(range(n))
    if t in ("none", ""):
        return []
    m = re.fullmatch(r"(last|first):(\d+)", t)
    if m:
        k = min(int(m.group(2)), n)
        return list(range(n - k, n)) if m.group(1) == "last" else list(range(k))
    out = set()
    for part in t.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    bad = [i for i in out if i < 0 or i >= n]
    if bad:
        raise ValueError(f"{what}: index {bad} out of range 0..{n - 1}")
    return sorted(out)


def parse_choice_list(text, allowed, what):
    if text is None:
        return []
    t = text.strip().lower()
    if t == "all":
        return list(allowed)
    if t in ("none", ""):
        return []
    items = [x.strip() for x in re.split(r"[,+ ]", t) if x.strip()]
    bad = [x for x in items if x not in allowed]
    if bad:
        raise ValueError(f"{what}: unknown {bad}; choose from {list(allowed)}")
    return [x for x in allowed if x in items]            # canonical order


def _check_architecture(model):
    """Fail loudly if this is not the VoxTell layout the selection code assumes."""
    need = ["encoder", "decoder", "transformer_decoder", "project_text_embed",
            "project_bottleneck_embed", "project_to_decoder_channels"]
    miss = [n for n in need if not hasattr(model, n)]
    if miss:
        raise RuntimeError(f"not a VoxTellModel (missing {miss})")
    layer0 = model.transformer_decoder.layers[0]
    if not getattr(layer0, "normalize_before", False):
        raise RuntimeError("transformer layers are post-norm: self_attn IS used in this VoxTell "
                           "version; update voxtell_lora.select_targets before training")
    if not isinstance(layer0.multihead_attn, nn.MultiheadAttention) or \
            not layer0.multihead_attn._qkv_same_embed_dim:
        raise RuntimeError("unexpected attention layout (expected packed in_proj_weight)")


def select_targets(model, cfg):
    """-> list of dicts {name, module, param, blocks, group}. cfg is a LoRAConfig dict."""
    _check_architecture(model)
    targets = []

    def add(name, module, param="weight", blocks=None, group=""):
        targets.append(dict(name=name, module=module, param=param, blocks=blocks, group=group))

    # ---------------- prompt decoder ----------------
    if "prompt_decoder" in cfg["modules"]:
        layers = model.transformer_decoder.layers
        sel = parse_index_selection(cfg["pd_layers"], len(layers), "--pd-layers")
        for i in sel:
            L = layers[i]
            if "attn" in cfg["pd_targets"]:
                d = L.multihead_attn.embed_dim
                qkv = [(0, d, "q" in cfg["attn_proj"]), (d, 2 * d, "k" in cfg["attn_proj"]),
                       (2 * d, 3 * d, "v" in cfg["attn_proj"])]
                if any(a for _, _, a in qkv):
                    add(f"transformer_decoder.layers.{i}.multihead_attn", L.multihead_attn,
                        "in_proj_weight", qkv, "pd_attn")
                if "o" in cfg["attn_proj"]:
                    add(f"transformer_decoder.layers.{i}.multihead_attn.out_proj",
                        L.multihead_attn.out_proj, group="pd_attn")
            if "mlp" in cfg["pd_targets"]:
                add(f"transformer_decoder.layers.{i}.linear1", L.linear1, group="pd_mlp")
                add(f"transformer_decoder.layers.{i}.linear2", L.linear2, group="pd_mlp")
        if "proj" in cfg["pd_targets"]:
            for top in ("project_text_embed", "project_bottleneck_embed"):
                for j, m in enumerate(getattr(model, top)):
                    if isinstance(m, nn.Linear):
                        add(f"{top}.{j}", m, group="pd_proj")
            for k, seq in enumerate(model.project_to_decoder_channels):
                for j, m in enumerate(seq):
                    if isinstance(m, nn.Linear):
                        add(f"project_to_decoder_channels.{k}.{j}", m, group="pd_proj")

    # ---------------- image encoder ----------------
    if "image_encoder" in cfg["modules"]:
        enc = model.encoder
        sel = parse_index_selection(cfg["enc_stages"], len(enc.stages), "--enc-stages")
        roots = []
        if 0 in sel and getattr(enc, "stem", None) is not None:
            roots.append(("encoder.stem", enc.stem))
        roots += [(f"encoder.stages.{i}", enc.stages[i]) for i in sel]
        for prefix, root in roots:
            for n, m in root.named_modules():
                if isinstance(m, nn.Conv3d):
                    add(f"{prefix}.{n}" if n else prefix, m, group="enc_conv")

    # ---------------- image decoder ----------------
    if "image_decoder" in cfg["modules"]:
        dec = model.decoder
        sel = parse_index_selection(cfg["dec_stages"], len(dec.stages), "--dec-stages")
        for j in sel:
            if "transp" in cfg["dec_targets"]:
                add(f"decoder.transpconvs.{j}", dec.transpconvs[j], group="dec_transp")
            if "conv" in cfg["dec_targets"]:
                for n, m in dec.stages[j].named_modules():
                    if isinstance(m, nn.Conv3d):
                        add(f"decoder.stages.{j}.{n}", m, group="dec_conv")

    # the same tensor must never be adapted twice (encoder convs are aliased in
    # ConvDropoutNormReLU.conv and .all_modules; decoder.encoder IS model.encoder)
    seen, uniq = set(), []
    for t in targets:
        key = (id(t["module"]), t["param"])
        if key not in seen:
            seen.add(key)
            uniq.append(t)
    return uniq


# =============================================================================
# inject / save / load / merge
# =============================================================================

def default_config(**kw):
    cfg = dict(modules=["prompt_decoder"], pd_targets=["attn"], attn_proj="qkvo", pd_layers="all",
               enc_stages="all", dec_stages="all", dec_targets=["conv", "transp"],
               rank=8, alpha=16.0, conv_rank=None, conv_alpha=None,
               train_norm=False, train_bias=False)
    cfg.update(kw)
    return cfg


def freeze_all(model):
    for p in model.parameters():
        p.requires_grad_(False)


def inject_lora(model, cfg):
    """Freeze VoxTell and add LoRA to the selected weights. Returns the target list."""
    freeze_all(model)
    targets = select_targets(model, cfg)
    for t in targets:
        W = getattr(t["module"], t["param"])
        is_conv = W.dim() > 2
        r = cfg["conv_rank"] if (is_conv and cfg.get("conv_rank")) else cfg["rank"]
        a = cfg["conv_alpha"] if (is_conv and cfg.get("conv_alpha")) else cfg["alpha"]
        r = max(1, min(int(r), W.shape[0], W[0].numel()))
        lora = LoRADelta(W.detach(), r, a, t["blocks"]).to(W.device)
        parametrize.register_parametrization(t["module"], t["param"], lora, unsafe=False)
        t["lora"] = lora
        t["rank"] = r
        # the frozen original stays frozen
        getattr(t["module"].parametrizations, t["param"]).original.requires_grad_(False)

    # optional extras inside the adapted modules
    if cfg.get("train_norm") or cfg.get("train_bias"):
        roots = {"prompt_decoder": [model.transformer_decoder, model.project_text_embed,
                                    model.project_bottleneck_embed, model.project_to_decoder_channels],
                 "image_encoder": [model.encoder],
                 "image_decoder": [model.decoder.stages, model.decoder.transpconvs]}
        for mod in cfg["modules"]:
            for root in roots[mod]:
                for mname, m in root.named_modules():
                    # self_attn and its norm1 are never used (forward_pre): leave frozen
                    if "self_attn" in mname or mname.endswith("norm1"):
                        continue
                    if cfg.get("train_norm") and isinstance(m, (nn.LayerNorm, nn.InstanceNorm3d,
                                                                nn.BatchNorm3d, nn.GroupNorm)):
                        for p in m.parameters(recurse=False):
                            p.requires_grad_(True)
                    if cfg.get("train_bias") and isinstance(m, (nn.Linear, nn.Conv3d,
                                                                nn.ConvTranspose3d)):
                        if m.bias is not None:
                            m.bias.requires_grad_(True)
                    if cfg.get("train_bias") and isinstance(m, nn.MultiheadAttention):
                        if m.in_proj_bias is not None:
                            m.in_proj_bias.requires_grad_(True)
    return targets


def lora_state(targets):
    """Only the adapter tensors (A, B per target)."""
    out = {}
    for t in targets:
        for k, p in t["lora"].state_dict().items():
            out[f"{t['name']}.{t['param']}.{k}"] = p.detach().cpu().clone()
    return out


def extra_trainable_state(model):
    """Norm / bias parameters that were unfrozen with --train-norm / --train-bias."""
    out = {}
    for n, p in model.named_parameters():
        if p.requires_grad and ".parametrizations." not in n:
            out[n] = p.detach().cpu().clone()
    return out


def load_lora_state(targets, state, model=None, extra=None):
    missing = []
    for t in targets:
        pre = f"{t['name']}.{t['param']}."
        sub = {k[len(pre):]: v for k, v in state.items() if k.startswith(pre)}
        if not sub:
            missing.append(t["name"])
            continue
        t["lora"].load_state_dict(sub, strict=True)
    if missing:
        raise RuntimeError(f"adapter file has no weights for {len(missing)} targets, "
                           f"e.g. {missing[:3]} (config mismatch?)")
    if extra and model is not None:
        params = dict(model.named_parameters())
        for n, v in extra.items():
            if n not in params:
                raise RuntimeError(f"extra parameter {n} not in model")
            with torch.no_grad():
                params[n].copy_(v.to(params[n].device))


def set_lora_enabled(targets, on=True):
    for t in targets:
        t["lora"].enabled = bool(on)


def merge_lora(targets):
    """Bake W + BA into the plain weight; the model is plain VoxTell again
    (state_dict keys identical to the original checkpoint)."""
    for t in targets:
        if parametrize.is_parametrized(t["module"], t["param"]):
            parametrize.remove_parametrizations(t["module"], t["param"], leave_parametrized=True)


def count_params(model, targets):
    total = sum(p.numel() for n, p in model.named_parameters() if ".parametrizations." not in n
                or n.endswith(".original"))
    lora = sum(t["lora"].n_params() for t in targets)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    by_group = {}
    for t in targets:
        g = by_group.setdefault(t["group"], {"tensors": 0, "params": 0})
        g["tensors"] += 1
        g["params"] += t["lora"].n_params()
    return dict(base_params=total, lora_params=lora, trainable_params=trainable,
                trainable_pct=100.0 * trainable / max(total, 1), by_group=by_group)


def describe(targets):
    return [dict(name=t["name"], param=t["param"], group=t["group"], rank=t["rank"],
                 blocks="".join(c for c, (_, _, a) in zip("qkv", t["blocks"]) if a) if t["blocks"] else "",
                 shape=list(getattr(t["module"].parametrizations, t["param"]).original.shape),
                 lora_params=t["lora"].n_params()) for t in targets]


def save_adapter(path, targets, cfg, model=None, meta=None):
    torch.save({"format": "voxtell-lora-v1", "config": cfg, "lora": lora_state(targets),
                "extra": extra_trainable_state(model) if model is not None else {},
                "meta": meta or {}}, path)


def read_adapter_config(path):
    return torch.load(path, map_location="cpu", weights_only=False)["config"]


def apply_adapter_file(model, path):
    """Load an adapter saved by save_adapter onto a plain VoxTellModel."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    targets = inject_lora(model, ck["config"])
    load_lora_state(targets, ck["lora"], model, ck.get("extra"))
    return targets, ck


if __name__ == "__main__":
    print(json.dumps(default_config(), indent=1))
