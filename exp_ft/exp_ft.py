#!/usr/bin/env python3
"""
exp_ft.py -- fine-tuning arm of the VoxTell language study (one locked LoRA setting).

Commands (run from any folder; see README.md for the full protocol):

  splits      5-fold patient-level split of the training cohort (TUM H&N)     CPU
  prepare     preprocessing cache (+ prompt embeddings with --embed)          CPU
  train       train the adapters for one fold / seed / LR                     GPU
  lr-sanity   train fold 0 with each candidate LR, keep the best inner-val    GPU
  eval        zero-shot and fine-tuned predictions, all prompt sets, a cohort GPU
  check-batch prompts alone vs batched give the same logits (one case)       GPU
  compare-benchmark   zero-shot here vs the benchmark's exp_n2 results       CPU
  analyse     tables and figures for the paper                               CPU

Folder layout under --root:
  splits.json                folds and inner-validation patients
  cache/                     preprocessed TUM cases (float16, region around the OARs)
  text_embeddings.json       every prompt vector used (shared by all runs)
  runs/<run>/                config.json, train_log.csv, adapter_best.pt, adapter_final.pt,
                             eval/<cohort>/results.csv
  zeroshot/<cohort>/         zero-shot results (shared by all runs)
  lr_choice.json             result of lr-sanity
  analysis/                  tables (CSV) and figures (PNG + PDF)
"""

import argparse
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import ft_common as FC  # noqa: E402
import ft_config as C  # noqa: E402
import ft_data as FD  # noqa: E402
import ft_prompts as FP  # noqa: E402

DEFAULT_ROOT = os.environ.get("VOXTELL_FT_ROOT", "voxtell_ft")      # results root (splits, runs, evaluations, analysis)


# =============================================================================
# helpers
# =============================================================================

def structures_of(args):
    if args.structures.strip().lower() in ("hn", "default"):
        return list(C.OARS_HN)
    return [s.strip() for s in args.structures.split(",") if s.strip()]


def run_name(fold, seed, lr, n_train=0, tag=""):
    name = f"fold{fold}_seed{seed}_lr{lr:g}"
    if n_train:
        name += f"_K{n_train}"
    return name + (f"_{tag}" if tag else "")


def load_splits(root):
    s = FC.read_json(Path(root) / "splits.json")
    if s is None:
        FC.die(f"{Path(root) / 'splits.json'} not found: run `exp_ft.py splits` first")
    return s


def resolve_lr(args, root):
    if str(args.lr).lower() != "auto":
        return float(args.lr)
    ch = FC.read_json(Path(root) / "lr_choice.json")
    if ch is None:
        FC.die("--lr auto needs lr_choice.json: run `exp_ft.py lr-sanity` first, or give --lr")
    return float(ch["lr"])


def eval_sets(names, structures, prompt_dir):
    out = []
    for n in names:
        st = FP.prompt_set(n, structures, prompt_dir)
        if not st["prompts"]:
            FC.log(f"prompt set {n}: no prompts for these structures, skipped")
            continue
        out.append(st)
    return out


def build_model(args):
    import torch
    torch.backends.cudnn.benchmark = False
    predictor = FC.make_predictor(args.device, args.model_dir)
    return predictor, predictor.network, predictor.device


def expected_patch(model):
    n_tok = model.pos_embed.shape[0]
    side = round(n_tok ** (1 / 3))
    stride = 2 ** model.selected_decoder_layer
    return [side * stride] * 3 if side ** 3 == n_tok else None


def lora_cfg(args):
    import voxtell_lora as VL
    return VL.default_config(modules=list(C.LORA["modules"]), pd_targets=list(C.LORA["pd_targets"]),
                             attn_proj=C.LORA["attn_proj"], pd_layers=C.LORA["pd_layers"],
                             rank=args.rank, alpha=args.alpha if args.alpha else 2.0 * args.rank)


def json_roundtrip(obj):
    import json
    return json.loads(json.dumps(obj, default=str))


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =============================================================================
# commands
# =============================================================================

def cmd_splits(args):
    root = Path(args.root)
    FC.check_writable(root)
    structures = structures_of(args)
    ct = FD.discover_cases(args.data, args.ct_pattern)
    cases = FD.cases_with_gt(args.data, sorted(ct), structures, args.gt_pattern)
    if args.cases:
        want = [c.strip() for c in args.cases.split(",") if c.strip()]
        cases = [c for c in cases if c in want]
    dropped = len(ct) - len(cases)
    p = root / "splits.json"
    old = FC.read_json(p)
    folds = FD.make_folds(cases, args.n_folds, args.split_seed)
    per_fold = []
    for k in range(args.n_folds):
        sp = FD.make_split(cases, k, args.n_folds, args.split_seed, args.val_frac)
        per_fold.append(dict(train=sp["train"], val=sp["val"], test=sp["test"]))
    new = dict(data=str(Path(args.data).resolve()), structures=structures, cases=cases,
               n_folds=args.n_folds, split_seed=args.split_seed, val_frac=args.val_frac,
               folds=folds, per_fold=per_fold, created=datetime.now().isoformat(timespec="seconds"))
    if old and not args.force:
        same = {k: old.get(k) for k in ("cases", "n_folds", "split_seed", "val_frac", "folds")} == \
               {k: new.get(k) for k in ("cases", "n_folds", "split_seed", "val_frac", "folds")}
        if same:
            FC.log(f"splits.json unchanged ({len(cases)} cases)")
            return
        FC.die("splits.json exists with a different split; runs depend on it. Use --force only before "
               "any run was trained.")
    FC.write_json(p, new)
    FC.log(f"{len(cases)} cases ({dropped} without any of the {len(structures)} OARs left out), "
           f"{args.n_folds} folds of {[len(f) for f in folds]}; inner validation "
           f"{[len(f['val']) for f in per_fold]} patients per fold -> {p}")


def all_train_texts(structures, prompt_dir):
    tp = FP.training_prompts(structures, prompt_dir=prompt_dir)
    neg = FP.negative_prompts()
    texts = [t for lang in tp.values() for v in lang.values() for t in v]
    texts += [t for v in neg.values() for t in v]
    return tp, neg, texts


def cmd_prepare(args):
    root = Path(args.root)
    sp = load_splits(root)
    structures = sp["structures"]
    ct = FD.discover_cases(sp["data"], args.ct_pattern)
    errlog = FC.ErrorLog(root)
    FD.preprocess_all(sp["cases"], ct, sp["data"], structures, root / "cache", log=FC.log, errlog=errlog,
                      gt_pattern=args.gt_pattern)
    if args.embed:
        predictor = FC.make_predictor(args.device, args.model_dir)
        _, _, texts = all_train_texts(structures, args.prompt_dir)
        sets = eval_sets(args.sets.split(","), structures, args.prompt_dir)
        FC.prepare_embeddings(predictor, texts + FP.all_prompt_texts(sets), root / "text_embeddings.json",
                              args.embedding_cache)
    FC.log("prepare done")


def train_one(args, fold, seed, lr, n_train=0, tag=""):
    import torch
    import ft_train as FT
    import voxtell_lora as VL
    root = Path(args.root)
    sp = load_splits(root)
    structures = sp["structures"]
    split = FD.make_split(sp["cases"], fold, sp["n_folds"], sp["split_seed"], sp["val_frac"],
                          n_train=n_train, subset_seed=seed)
    pf = sp["per_fold"][fold]
    if split["test"] != pf["test"] or split["val"] != pf["val"]:
        FC.die("split differs from splits.json (code or settings changed?)")
    name = run_name(fold, seed, lr, n_train, tag)
    out = root / "runs" / name
    if (out / "adapter_final.pt").exists() and not args.dry_run:
        FC.log(f"run {name}: finished earlier, not retrained")
        return out, "finished-earlier"
    FC.check_writable(out)
    errlog = FC.ErrorLog(out)
    FC.log(f"run {name}: {len(split['train'])} train, {len(split['val'])} inner-val, {len(split['test'])} test")

    ct = FD.discover_cases(sp["data"], args.ct_pattern)
    metas = FD.preprocess_all(split["train"] + split["val"], ct, sp["data"], structures, root / "cache",
                              log=lambda m: None, errlog=errlog, gt_pattern=args.gt_pattern)

    seed_everything(seed)
    predictor, model, device = build_model(args)
    need = expected_patch(model)
    patch = list(predictor.patch_size)
    if need is None or patch != need:
        FC.die(f"patch {patch} does not match the prompt decoder's positional encoding ({need})")
    tp, neg, texts = all_train_texts(structures, args.prompt_dir)
    FC.prepare_embeddings(predictor, texts, root / "text_embeddings.json", args.embedding_cache)
    index, table = FC.embedding_table(predictor, texts, device)

    cfg = lora_cfg(args)
    torch.manual_seed(seed)                        # adapter initialisation depends on the seed
    targets = VL.inject_lora(model, cfg)
    model.to(device)
    counts = VL.count_params(model, targets)
    FC.write_json(out / "lora_targets.json", VL.describe(targets))
    FC.log(f"LoRA: {len(targets)} weights, {counts['lora_params'] / 1e6:.3f} M adapter parameters "
           f"({counts['trainable_pct']:.3f} % of {counts['base_params'] / 1e6:.0f} M)")

    aug = None if args.no_aug else dict(C.AUG)
    sampler = FD.PatchSampler(root / "cache", metas, split["train"], tp, neg, index, patch, args.n_pos,
                              args.n_neg, args.fg_prob, aug)
    val_sampler = FD.PatchSampler(root / "cache", metas, split["val"], tp, neg, index, patch, args.n_pos,
                                  args.n_neg, args.fg_prob, None) if split["val"] else None
    hp = dict(iterations=args.iterations, batch_size=args.batch_size, accumulate=args.accumulate, lr=lr,
              warmup=args.warmup, schedule=args.schedule, weight_decay=args.weight_decay,
              grad_clip=args.grad_clip, val_every=args.val_every, n_val_patches=args.n_val_patches,
              log_every=args.log_every, deep_supervision=not args.no_deep_supervision, amp=args.amp,
              grad_checkpoint=not args.no_grad_checkpoint, workers=args.workers, seed=seed)
    old = FC.read_json(out / "config.json")
    same_hp = {k: v for k, v in (old or {}).get("hyper", {}).items() if k != "workers"} == \
        {k: v for k, v in json_roundtrip(hp).items() if k != "workers"}
    if old and not args.dry_run and (not same_hp or old.get("lora") != json_roundtrip(cfg)
                                     or old.get("split", {}).get("train") != split["train"]):
        FC.die(f"{out} was started with other settings (config.json); use another --tag or delete the run")
    if not args.dry_run:
        FC.write_json(out / "config.json", dict(
            run=name, fold=fold, seed=seed, lr=lr, n_train=n_train, tag=tag, split=dict(
                train=split["train"], val=split["val"], test=split["test"]),
            structures=structures, lora=cfg, params=counts, hyper=hp, augmentation=aug,
            train_prompts=tp, negative_prompts=neg, patch=patch, n_pos=args.n_pos, n_neg=args.n_neg,
            fg_prob=args.fg_prob, voxtell_version=FC.HIO.voxtell_version(), torch=torch.__version__,
            device=str(device), started=datetime.now().isoformat(timespec="seconds")))
    t0 = time.time()
    status = FT.train(model, targets, cfg, sampler, val_sampler, table, device, out, resume=True,
                      dry_run=args.dry_run, errlog=errlog, **hp)
    if status == "done":
        c = FC.read_json(out / "config.json")
        c["train_hours"] = round((time.time() - t0) / 3600, 2)
        c["finished"] = datetime.now().isoformat(timespec="seconds")
        FC.write_json(out / "config.json", c)
    del model, predictor, targets, table
    FC.clear_vram()
    return out, status


def cmd_train(args):
    lr = resolve_lr(args, args.root)
    for seed in args.seeds:
        train_one(args, args.fold, seed, lr, args.n_train, args.tag)


def cmd_lr_sanity(args):
    root = Path(args.root)
    res = []
    for lr in args.candidates:
        out, _ = train_one(args, args.fold, args.seed, lr, 0, args.tag)
        rows = [r for r in FC.read_rows(out / "train_log.csv") if r.get("kind") == "val"]
        best = max((float(r["val_dice"]) for r in rows if int(float(r["iter"])) > 0), default=float("nan"))
        before = float(rows[0]["val_dice"]) if rows else float("nan")
        res.append(dict(lr=lr, run=out.name, best_val_dice=best, val_dice_before=before))
        FC.log(f"LR {lr:g}: best inner-val Dice {best:.4f} (before training {before:.4f})")
    ok = [r for r in res if np.isfinite(r["best_val_dice"])]
    if not ok:
        FC.die("no LR candidate finished with a validation score")
    top = max(r["best_val_dice"] for r in ok)
    # ties within 0.001 Dice: prefer the candidate closest to the design value (5e-4)
    near = [r for r in ok if top - r["best_val_dice"] <= 1e-3]
    pick = min(near, key=lambda r: abs(np.log10(r["lr"]) - np.log10(C.TRAIN["lr"])))
    FC.write_json(root / "lr_choice.json", dict(lr=pick["lr"], fold=args.fold, seed=args.seed,
                                                 candidates=res, chosen_run=pick["run"],
                                                 rule="highest inner-validation Dice (ties < 0.001: closest to 5e-4)",
                                                 decided=datetime.now().isoformat(timespec="seconds")))
    FC.write_rows(root / "lr_sanity.csv", res)
    FC.log(f"chosen LR {pick['lr']:g} -> {root / 'lr_choice.json'}")


def _cases_for(args, sp, run_cfg):
    if args.cases == "test":
        if run_cfg is None:
            FC.die("--cases test needs --run (the run's test fold)")
        return _shard(args, run_cfg["split"]["test"])
    ct = FD.discover_cases(args.data or sp["data"], args.ct_pattern)
    if args.cases == "all":
        return _shard(args, sorted(ct))
    return _shard(args, [c.strip() for c in args.cases.split(",") if c.strip()])


def _shard(args, cases):
    """--shard i/n: every n-th case from the i-th (0-based), so n processes split a cohort without overlap."""
    if not getattr(args, "shard", None):
        return cases
    try:
        i, n = (int(x) for x in args.shard.split("/"))
        assert 0 <= i < n
    except (ValueError, AssertionError):
        FC.die(f"--shard takes i/n with 0 <= i < n, got {args.shard}")
    return cases[i::n]


def cmd_eval(args):
    import torch
    import ft_eval as FE
    import voxtell_lora as VL
    root = Path(args.root)
    sp = load_splits(root)
    structures = structures_of(args) if args.structures != "hn" else sp["structures"]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not set(models) <= {"zs", "ft"}:
        FC.die("--models takes zs, ft or zs,ft")
    runs = [r.strip() for r in (args.run or "").split(",") if r.strip()]
    if "ft" in models and not runs:
        FC.die("--models ft needs --run")
    data = args.data or sp["data"]
    predictor, model, device = build_model(args)
    sets = eval_sets(args.sets.split(","), structures, args.prompt_dir)
    FC.prepare_embeddings(predictor, FP.all_prompt_texts(sets), root / "text_embeddings.json",
                          args.embedding_cache)
    prompt_hash = FC.hashlib.sha256(repr([(s["name"], sorted(s["prompts"].items())) for s in sets])
                                    .encode()).hexdigest()[:16]
    common = dict(sets=[s["name"] for s in sets], prompts=prompt_hash, structures=structures,
                  prompt_batch=args.prompt_batch, crop_z=sorted(args.crop_z), voxtell=FC.HIO.voxtell_version(),
                  model_dir=os.environ.get("VOXTELL_MODEL", ""), data=str(Path(data).resolve()))
    # --out: write to a separate folder (e.g. example masks for figures); the finished results stay untouched
    base = Path(args.out) if args.out else root
    zs_dir = base / "zeroshot" / args.cohort if "zs" in models else None
    errlog = FC.ErrorLog(root)
    model.eval()
    if not runs:                                   # zero-shot only
        cases = _cases_for(args, sp, None)
        FE.evaluate_cohort(predictor, [], cohort=args.cohort, data_root=data, cases=cases,
                           structures=structures, sets=sets, zs_dir=zs_dir, run_info=dict(run="zeroshot"),
                           ct_pattern=args.ct_pattern, gt_pattern=args.gt_pattern,
                           prompt_batch=args.prompt_batch, crop_z=set(args.crop_z),
                           save_masks=args.save_masks, errlog=errlog, zs_stamp=dict(common, model="zs"))
        return
    targets, targets_cfg = None, None
    for r in runs:
        rd = root / "runs" / r
        cfg = FC.read_json(rd / "config.json")
        if cfg is None:
            FC.die(f"run not found: {rd}")
        ad = rd / f"adapter_{args.adapter}.pt"
        if not ad.exists():
            FC.die(f"{ad} not found (training not finished?)")
        ck = torch.load(ad, map_location="cpu", weights_only=False)
        if targets is None:
            targets = VL.inject_lora(model, ck["config"])
            model.to(device)
        elif ck["config"] != targets_cfg:
            FC.die("runs with different LoRA settings cannot share one eval call")
        targets_cfg = ck["config"]
        VL.load_lora_state(targets, ck["lora"], model, ck.get("extra"))
        model.eval()
        cases = _cases_for(args, sp, cfg)
        if args.cohort == "tum" and args.cases != "test":
            leak = set(cases) & set(cfg["split"]["train"] + cfg["split"]["val"])
            if leak:
                FC.die(f"{len(leak)} evaluation cases were used for training in {r}")
        import ft_train as FT
        info = dict(run=r, fold=cfg["fold"], seed=cfg["seed"], lr=cfg["lr"], n_train=cfg["n_train"],
                    adapter=args.adapter, adapter_iter=ck.get("meta", {}).get("iter", ""))
        FE.evaluate_cohort(predictor, targets, cohort=args.cohort, data_root=data, cases=cases,
                           structures=structures, sets=sets,
                           ft_dir=(base / "runs" / r if args.out else rd) / "eval" / args.cohort,
                           zs_dir=zs_dir, run_info=info, ct_pattern=args.ct_pattern, gt_pattern=args.gt_pattern,
                           prompt_batch=args.prompt_batch, crop_z=set(args.crop_z), save_masks=args.save_masks,
                           errlog=errlog, ft_stamp=dict(common, model="ft", run=r, adapter=args.adapter,
                                                        adapter_hash=FT.adapter_hash(ck["lora"])),
                           zs_stamp=dict(common, model="zs"))


def cmd_check_batch(args):
    import ft_eval as FE
    root = Path(args.root)
    sp = FC.read_json(root / "splits.json") or {}
    data = args.data or sp.get("data")
    structures = structures_of(args)
    predictor, model, device = build_model(args)
    st = FP.prompt_set(args.set, structures, args.prompt_dir)
    prompts = [st["prompts"][s] for s in structures if s in st["prompts"]]
    FC.prepare_embeddings(predictor, prompts, root / "text_embeddings.json", args.embedding_cache)
    ct = FD.discover_cases(data, args.ct_pattern)
    case = args.case or sorted(ct)[0]
    model.eval()
    res = FE.check_batch_invariance(predictor, ct[case], prompts)
    res.update(case=case, set=args.set, device=str(device), time=datetime.now().isoformat(timespec="seconds"))
    FC.write_json(root / "check_batch.json", res)
    FC.log(f"batched vs alone ({res['n_prompts']} prompts, {case}): max |logit diff| "
           f"{res['max_abs_logit_diff']:.2e} (largest |logit| {res['max_abs_logit']:.1f}; float16 rounding), "
           f"{res['n_voxels_differ']} voxels differ, min Dice {res['min_dice']:.6f}")


def cmd_compare_benchmark(args):
    import ft_analysis as FA
    FA.EXCLUDE_CASES = FA.read_exclude_cases(args.exclude_cases)
    FA.compare_benchmark(Path(args.root), args.cohort, Path(args.bench),
                         Path(args.out) if args.out else Path(args.root) / "analysis")


def cmd_analyse(args):
    import ft_analysis as FA
    FA.EXCLUDE_CASES = FA.read_exclude_cases(args.exclude_cases)
    excl = {}
    for item in args.exclude_pairs:
        if "=" not in item:
            FC.die(f"--exclude-pairs takes COHORT=@file, got {item}")
        co, f = item.split("=", 1)
        pairs = set()
        for line in Path(f.lstrip("@")).read_text(encoding="utf-8").splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 2 and parts[0] and parts[0] != "case":
                pairs.add((parts[0], parts[1]))
        excl[co] = pairs
    import re
    rules = [tuple(x.split("=", 1)) for x in args.group_rules.split(";") if "=" in x]
    groups = {}
    for item in args.groups:
        if "=" not in item:
            FC.die(f"--groups takes COHORT=@case_groups.csv, got {item}")
        co, f = item.split("=", 1)
        g = {}
        for r in FC.read_rows(Path(f.lstrip("@"))):
            g[r["case"]] = next((lab for lab, rx in rules if re.search(rx, r["group"], re.I)), r["group"]) \
                if rules else r["group"]
        groups[co] = g
    FA.run_all(Path(args.root), out=Path(args.out) if args.out else None, cohorts=args.cohorts,
               exclude_pairs=excl, negatives_apart=not args.negatives_together, groups=groups,
               main_seed=args.main_seed, n_boot=args.n_boot, figures=not args.no_figures)


# =============================================================================
# argument parser
# =============================================================================

def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    g = common.add_argument_group("common")
    g.add_argument("--root", default=DEFAULT_ROOT, help=f"results root (default {DEFAULT_ROOT})")
    g.add_argument("--structures", default="hn", help="'hn' = the 14 TUM OARs, or a comma list")
    g.add_argument("--ct-pattern", default=C.CT_PATTERN)
    g.add_argument("--gt-pattern", default=C.GT_PATTERN)
    g.add_argument("--prompt-dir", default=str(C.PROMPT_DIR), help="folder with <code>_n2.json prompt files")
    g.add_argument("--embedding-cache", nargs="*", default=[],
                   help="extra text_embeddings.json files to reuse (e.g. the benchmark runs')")
    g.add_argument("--device", default="auto")
    g.add_argument("--model-dir", default=None, help="VoxTell model folder (default: VOXTELL_MODEL / HF cache)")

    trainargs = argparse.ArgumentParser(add_help=False)
    T = C.TRAIN
    g = trainargs.add_argument_group("training (defaults = the locked design in ft_config.py)")
    g.add_argument("--fold", type=int, default=0)
    g.add_argument("--lr", default=str(T["lr"]), help="learning rate, or 'auto' = lr_choice.json")
    g.add_argument("--rank", type=int, default=C.LORA["rank"])
    g.add_argument("--alpha", type=float, default=C.LORA["alpha"])
    g.add_argument("--iterations", type=int, default=T["iterations"])
    g.add_argument("--batch-size", type=int, default=T["batch_size"])
    g.add_argument("--accumulate", type=int, default=T["accumulate"])
    g.add_argument("--warmup", type=int, default=T["warmup"])
    g.add_argument("--schedule", choices=["cosine", "poly", "constant"], default=T["schedule"])
    g.add_argument("--weight-decay", type=float, default=T["weight_decay"])
    g.add_argument("--grad-clip", type=float, default=T["grad_clip"])
    g.add_argument("--n-pos", type=int, default=T["n_pos"])
    g.add_argument("--n-neg", type=int, default=T["n_neg"])
    g.add_argument("--fg-prob", type=float, default=T["fg_prob"])
    g.add_argument("--val-every", type=int, default=T["val_every"])
    g.add_argument("--n-val-patches", type=int, default=T["n_val_patches"])
    g.add_argument("--log-every", type=int, default=T["log_every"])
    g.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default=T["amp"])
    g.add_argument("--workers", type=int, default=T["workers"])
    g.add_argument("--no-aug", action="store_true")
    g.add_argument("--no-deep-supervision", action="store_true")
    g.add_argument("--no-grad-checkpoint", action="store_true")
    g.add_argument("--dry-run", type=int, default=0, help="train N iterations, print speed and GPU memory, stop")
    g.add_argument("--tag", default="", help="suffix for the run name")

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("splits", parents=[common], help="make the cross-validation split")
    s.add_argument("--data", required=True, help="training cohort in the HaN-Seg layout (TUM H&N)")
    s.add_argument("--cases", default="", help="restrict to these cases (comma list)")
    s.add_argument("--n-folds", type=int, default=C.SPLIT["n_folds"])
    s.add_argument("--split-seed", type=int, default=C.SPLIT["split_seed"])
    s.add_argument("--val-frac", type=float, default=C.SPLIT["val_frac"])
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_splits)

    s = sub.add_parser("prepare", parents=[common], help="preprocess all cases (and embed prompts)")
    s.add_argument("--embed", action="store_true", help="also embed all training and evaluation prompts")
    s.add_argument("--sets", default=",".join(C.EVAL_SETS))
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("train", parents=[common, trainargs], help="train one fold")
    s.add_argument("--seeds", type=int, nargs="+", default=[0])
    s.add_argument("--n-train", type=int, default=0, help="learning curve: K training patients (0 = all)")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("lr-sanity", parents=[common, trainargs], help="pick the LR on fold-0 inner validation")
    s.add_argument("--candidates", type=float, nargs="+", default=list(T["lr_candidates"]))
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_lr_sanity)

    s = sub.add_parser("eval", parents=[common], help="evaluate zero-shot and fine-tuned models")
    s.add_argument("--cohort", required=True, help="name, e.g. tum, hanseg, radcure, tum_pelvis")
    s.add_argument("--data", default=None, help="cohort folder (default: the training cohort)")
    s.add_argument("--run", default=None, help="run name(s) under runs/, comma separated")
    s.add_argument("--cases", default="test", help="test (the run's test fold) | all | comma list")
    s.add_argument("--models", default="zs,ft")
    s.add_argument("--adapter", choices=["best", "final"], default="best")
    s.add_argument("--sets", default=",".join(C.EVAL_SETS))
    s.add_argument("--prompt-batch", type=int, default=14)
    s.add_argument("--crop-z", nargs="*", default=[], help="structures scored only on their GT slices")
    s.add_argument("--save-masks", default="none", help="none | all | comma list of cases")
    s.add_argument("--out", default=None, help="write results and masks here instead of under --root "
                   "(the root still supplies splits.json and the adapters); cases already done there are skipped")
    s.add_argument("--shard", default=None, help="i/n: only every n-th case from the i-th (0-based); n parallel "
                   "processes split the cases, results go to the same folders")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("check-batch", parents=[common], help="prompts alone vs together")
    s.add_argument("--data", default=None)
    s.add_argument("--case", default=None)
    s.add_argument("--set", default="EN_C2")
    s.set_defaults(func=cmd_check_batch)

    s = sub.add_parser("compare-benchmark", parents=[common], help="zero-shot here vs exp_n2 results")
    s.add_argument("--cohort", default="tum")
    s.add_argument("--bench", required=True, help="the pipeline's <work>/results folder (exp_n2_<code>/results.csv)")
    s.add_argument("--out", default=None, help="default <root>/analysis")
    s.add_argument("--exclude-cases", nargs="*", default=[], help="as for analyse")
    s.set_defaults(func=cmd_compare_benchmark)

    s = sub.add_parser("analyse", parents=[common], help="tables and figures")
    s.add_argument("--out", default=None, help="default <root>/analysis")
    s.add_argument("--cohorts", nargs="*", default=None, help="default: every evaluated cohort")
    s.add_argument("--main-seed", type=int, default=0)
    s.add_argument("--n-boot", type=int, default=C.ANALYSIS["n_boot"])
    s.add_argument("--no-figures", action="store_true")
    s.add_argument("--exclude-pairs", nargs="*", default=[],
                   help="COHORT=@file of case,structure pairs left out, e.g. tum_pelvis=@<pelvis work>/results/"
                        "scope_pooled.txt (the pelvic patient scope)")
    s.add_argument("--groups", nargs="*", default=[],
                   help="COHORT=@csv with columns case, group (e.g. <pelvis data>/_prep/case_groups.csv): "
                        "results per group (tumour site)")
    s.add_argument("--group-rules", default="",
                   help="label=regex;... on the group column, first match wins (e.g. the TUM tumour sites)")
    s.add_argument("--exclude-cases", nargs="*", default=[],
                   help="COHORT=@duplicates.csv:all|surplus (a table of duplicate scans with the columns group, case): cases left "
                        "out of every analysis. all = every case of a group, surplus = all but one")
    s.add_argument("--negatives-together", action="store_true",
                   help="keep OARs prompted with a training negative (e.g. kidneys) in their cohort "
                        "(default: analysed apart as <cohort>_negatives)")
    s.set_defaults(func=cmd_analyse)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
