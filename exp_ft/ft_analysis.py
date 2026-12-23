"""
ft_analysis.py -- statistics of the fine-tuning arm (no GPU).

Unit of analysis: the contour (case x OAR); the unit of replication and of every
resampling is the PATIENT (case), because contours of one patient are correlated.

Tables written to <root>/analysis/ (all CSV):
  contours_<cohort>.csv        one row per contour x prompt set: zs and ft Dice, surface Dice (NSD) at 1/2/3 mm,
                               HD95, added path length (APL, 1 mm; absolute in cm and relative to the reference
                               contour length), their differences, failure flags, agreement with English
  surface_by_set_<cohort>.csv  per prompt set: zs and ft NSD at 1/2/3 mm and APL, ft - zs with patient bootstrap CI
  primary_gap.csv              PRIMARY ENDPOINT (TUM): change of each language's gap to English,
                               delta_gap = (ft[S] - ft[EN]) - (zs[S] - zs[EN]), patient bootstrap CI,
                               Wilcoxon signed-rank on patient means, Holm over prompt sets
  delta_by_set_<cohort>.csv    ft - zs per prompt set (Dice, NSD 2 mm, failure and empty rates)
  cell_grid.csv                seen / unseen language x seen / unseen wording (TUM)
  per_oar_<cohort>.csv         ft - zs per prompt set x OAR, Holm within each prompt set
  retention.csv                non-inferiority of ft vs zs on the other cohorts (margin in ft_config)
  negative_transfer_<cohort>.csv  OARs prompted with a training negative (e.g. kidneys on pelvic CTs): does
                               'organ -> empty' learned on H&N carry over? (exact trained text vs other wording)
  translate_comparator.csv     fine-tuned non-English prompt vs zero-shot English prompt
                               (= a perfect translation, translate-then-prompt)
  selfcheck.csv                cross-lingual self-check: AUROC of 1 - Dice(prompt, English prompt)
                               for failures, zs vs ft, patient bootstrap of the difference
  training_summary.csv         per run: best iteration, inner-validation Dice before / best / final
  seeds.csv                    fold-0 runs with different seeds: test Dice per prompt set
  learning_curve.csv           fold-0 runs with K training patients
  benchmark_check_<cohort>.csv zero-shot here vs the benchmark (compare-benchmark command)
"""

from pathlib import Path

import numpy as np

import ft_common as FC
import ft_config as C
import ft_prompts as FP

A = C.ANALYSIS
# per-contour metrics carried from the evaluation (hanseg_metrics.evaluate) into contours_<cohort>.csv
SURFACE_METRICS = ("nsd_1mm", "nsd_2mm", "nsd_3mm", "apl_1mm_cm", "rel_apl_1mm")
CONTOUR_METRICS = ("dice",) + SURFACE_METRICS + ("hd95_mm",)
DELTA_METRICS = ("dice",) + SURFACE_METRICS


# =============================================================================
# statistics
# =============================================================================

def holm(pvals):
    """Holm-Bonferroni adjusted p-values (NaN stays NaN)."""
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    if not len(ok):
        return out
    order = ok[np.argsort(p[ok])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def cluster_bootstrap_mean(values, clusters, n_boot=A["n_boot"], ci=A["ci"], seed=0):
    """Mean over observations with a CI from resampling clusters (patients).
    -> (mean, lo, hi, n_obs, n_clusters)."""
    v = np.asarray(values, float)
    c = np.asarray(clusters)
    ok = np.isfinite(v)
    v, c = v[ok], c[ok]
    if not len(v):
        return np.nan, np.nan, np.nan, 0, 0
    keys, inv = np.unique(c, return_inverse=True)
    sums = np.bincount(inv, weights=v, minlength=len(keys))
    cnts = np.bincount(inv, minlength=len(keys)).astype(float)
    mean = v.mean()
    if len(keys) < 2:
        return mean, np.nan, np.nan, len(v), len(keys)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = sums[idx].sum(1) / cnts[idx].sum(1)
    a = (1 - ci) / 2
    return mean, float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a)), len(v), len(keys)


def patient_wilcoxon(values, clusters):
    """Wilcoxon signed-rank test on per-patient means (two-sided). -> p (NaN if not testable)."""
    from scipy.stats import wilcoxon
    v = np.asarray(values, float)
    c = np.asarray(clusters)
    ok = np.isfinite(v)
    if ok.sum() == 0:
        return np.nan
    keys, inv = np.unique(c[ok], return_inverse=True)
    means = np.bincount(inv, weights=v[ok]) / np.bincount(inv)
    if len(means) < 2 or np.allclose(means, 0):
        return np.nan if len(means) < 2 else 1.0
    try:
        return float(wilcoxon(means, zero_method="wilcox").pvalue)
    except ValueError:
        return np.nan


def auroc(score, label):
    """Area under the ROC curve (ties count half). NaN without both classes."""
    from scipy.stats import rankdata
    s = np.asarray(score, float)
    y = np.asarray(label, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cluster_bootstrap_auroc(score, label, clusters, n_boot=2000, ci=A["ci"], seed=0, score2=None):
    """AUROC (or, with score2, AUROC(score) - AUROC(score2) on the same contours) with a
    patient-bootstrap CI. -> (value, lo, hi)."""
    s = np.asarray(score, float)
    y = np.asarray(label, bool)
    c = np.asarray(clusters)
    s2 = None if score2 is None else np.asarray(score2, float)

    def stat(ix):
        a = auroc(s[ix], y[ix])
        return a if s2 is None else a - auroc(s2[ix], y[ix])

    full = stat(np.arange(len(s)))
    keys = np.unique(c)
    groups = [np.where(c == k)[0] for k in keys]
    if len(keys) < 2 or not np.isfinite(full):
        return full, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        v = stat(np.concatenate([groups[i] for i in pick]))
        if np.isfinite(v):
            boots.append(v)
    if len(boots) < 10:
        return full, np.nan, np.nan
    a = (1 - ci) / 2
    return full, float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


# =============================================================================
# loading
# =============================================================================

def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def load_runs(root):
    """-> {run name: config dict} for every run with a config.json."""
    out = {}
    for d in sorted((Path(root) / "runs").glob("*")):
        cfg = FC.read_json(d / "config.json")
        if cfg:
            cfg["dir"] = str(d)
            out[d.name] = cfg
    return out


def main_lr(root, runs):
    ch = FC.read_json(Path(root) / "lr_choice.json")
    if ch:
        return float(ch["lr"])
    lrs = [float(c["lr"]) for c in runs.values() if not c.get("n_train") and not c.get("tag")]
    if not lrs:
        return None
    vals, counts = np.unique(lrs, return_counts=True)
    return float(vals[np.argmax(counts)])


def is_main(cfg, lr, main_seed):
    return (int(cfg.get("seed", -1)) == main_seed and not int(cfg.get("n_train", 0) or 0)
            and not cfg.get("tag") and lr is not None and abs(float(cfg["lr"]) - lr) < 1e-12)


def cohorts_in(root, runs):
    names = {p.name for p in (Path(root) / "zeroshot").glob("*") if p.is_dir()}
    for c in runs.values():
        names |= {p.name for p in (Path(c["dir"]) / "eval").glob("*") if p.is_dir() and "_old_" not in p.name}
    return sorted(n for n in names if "_old_" not in n)


EXCLUDE_CASES = {}          # {cohort: cases} left out of every analysis, e.g. scans that are in a cohort twice


def read_exclude_cases(items):
    """['COHORT=@file:all', 'COHORT=@file:surplus'] -> {cohort: set of cases}. The file has the columns group, case
    (a table of duplicate scans): 'all' drops every case of a group, 'surplus' keeps the first (sorted) one."""
    import csv
    out = {}
    for item in items or []:
        if "=" not in item:
            FC.die(f"--exclude-cases takes COHORT=@file:all|surplus, got {item}")
        co, f = item.split("=", 1)
        f, _, mode = f.lstrip("@").partition(":")
        mode = mode or "surplus"
        if mode not in ("all", "surplus"):
            FC.die(f"--exclude-cases: mode is all or surplus, got {mode}")
        groups = {}
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                groups.setdefault(r["group"], []).append(r["case"])
        s = out.setdefault(co, set())
        for g in groups.values():
            s.update(sorted(g) if mode == "all" else sorted(g)[1:])
    return out


def _keep(rows, cohort):
    ex = EXCLUDE_CASES.get(cohort)
    return [r for r in rows if r.get("case") not in ex] if ex else rows


def load_zs(root, cohort):
    return _keep(FC.read_rows(Path(root) / "zeroshot" / cohort / "results.csv"), cohort)


def load_ft(runs, cohort, select):
    rows = []
    for name, cfg in runs.items():
        if not select(cfg):
            continue
        rows += _keep(FC.read_rows(Path(cfg["dir"]) / "eval" / cohort / "results.csv"), cohort)
    return rows


def contour_table(zs_rows, ft_rows):
    """Join zs and ft per (case, structure, set). Several ft rows of one contour (external
    cohorts: one per fold) are averaged. -> list of dicts."""
    def key(r):
        return (r["case"], r["structure"], r["set"])
    ft = {}
    for r in ft_rows:
        ft.setdefault(key(r), []).append(r)
    out = []
    for r in zs_rows:
        k = key(r)
        if k not in ft:
            continue
        f = ft[k]
        rec = dict(case=r["case"], structure=r["structure"], set=r["set"], language=r["language"],
                   level=r["level"], n_ft=len(f))
        for m in CONTOUR_METRICS:
            rec[f"zs_{m}"] = _num(r.get(m))
            rec[f"ft_{m}"] = _nanmean([_num(x.get(m)) for x in f])
        rec["gt_path_cm"] = _num(r.get("gt_path_cm"))
        rec["zs_empty"] = _num(r.get("pred_empty"))
        rec["ft_empty"] = _nanmean([_num(x.get("pred_empty")) for x in f])
        rec["zs_agree"] = _num(r.get("agree_ref_dice"))
        rec["ft_agree"] = _nanmean([_num(x.get("agree_ref_dice")) for x in f])
        rec["delta_dice"] = rec["ft_dice"] - rec["zs_dice"]
        for m in DELTA_METRICS:
            if m != "dice":
                rec[f"delta_{m}"] = rec[f"ft_{m}"] - rec[f"zs_{m}"]
        out.append(rec)
    return out


def _nanmean(x):
    x = np.asarray(x, float)
    return float(np.mean(x[np.isfinite(x)])) if np.isfinite(x).any() else np.nan


def _col(rows, k):
    return np.array([_num(r.get(k)) for r in rows], float)


# =============================================================================
# analyses
# =============================================================================

def delta_by_set(contours, n_boot):
    out = []
    sets = sorted({r["set"] for r in contours}, key=_set_order)
    for s in sets:
        rr = [r for r in contours if r["set"] == s]
        cl = [r["case"] for r in rr]
        row = dict(set=s, **FP.classify_set(s), n_contours=len(rr), n_patients=len(set(cl)))
        for m in ("dice", "nsd_2mm"):
            d = _col(rr, f"delta_{m}")
            mean, lo, hi, _, _ = cluster_bootstrap_mean(d, cl, n_boot)
            row.update({f"zs_{m}": _nanmean(_col(rr, f"zs_{m}")), f"ft_{m}": _nanmean(_col(rr, f"ft_{m}")),
                        f"delta_{m}": mean, f"delta_{m}_lo": lo, f"delta_{m}_hi": hi})
        row["p_dice"] = patient_wilcoxon(_col(rr, "delta_dice"), cl)
        for m in ("zs", "ft"):
            row[f"{m}_fail_rate"] = float(np.mean(_col(rr, f"{m}_dice") < A["fail_dice"]))
            row[f"{m}_empty_rate"] = _nanmean(_col(rr, f"{m}_empty"))
        out.append(row)
    p = holm([r["p_dice"] for r in out])
    for r, q in zip(out, p):
        r["p_dice_holm"] = q
    return out


def surface_by_set(contours, n_boot):
    """Surface Dice at 1/2/3 mm and added path length per prompt set: zs, ft and ft - zs (patient bootstrap).
    Metrics missing from the results (older evaluations) come out as NaN."""
    out = []
    for s in sorted({r["set"] for r in contours}, key=_set_order):
        rr = [r for r in contours if r["set"] == s]
        cl = [r["case"] for r in rr]
        row = dict(set=s, n_contours=len(rr), n_patients=len(set(cl)),
                   gt_path_cm=_nanmean(_col(rr, "gt_path_cm")))
        for m in SURFACE_METRICS:
            row[f"zs_{m}"], row[f"ft_{m}"] = _nanmean(_col(rr, f"zs_{m}")), _nanmean(_col(rr, f"ft_{m}"))
            mean, lo, hi, _, _ = cluster_bootstrap_mean(_col(rr, f"delta_{m}"), cl, n_boot)
            row.update({f"delta_{m}": mean, f"delta_{m}_lo": lo, f"delta_{m}_hi": hi})
        out.append(row)
    return out


def _set_order(name):
    lang, level = FP.parse_set_name(name)
    order = ["EN", "DE", "ES", "FA", "LG", C.TG263]
    return (order.index(lang) if lang in order else 99, level)


def primary_gap(contours, n_boot):
    """Change of each prompt set's gap to its English reference (same contour)."""
    by = {}
    for r in contours:
        by[(r["case"], r["structure"], r["set"])] = r
    out = []
    sets = sorted({r["set"] for r in contours}, key=_set_order)
    for s in sets:
        ref = FP.reference_set_for(s)
        if ref == s:
            continue
        vals, cl, gz, gf = [], [], [], []
        for (case, st, ss), r in by.items():
            if ss != s or (case, st, ref) not in by:
                continue
            e = by[(case, st, ref)]
            g_zs = r["zs_dice"] - e["zs_dice"]
            g_ft = r["ft_dice"] - e["ft_dice"]
            gz.append(g_zs)
            gf.append(g_ft)
            vals.append(g_ft - g_zs)
            cl.append(case)
        if not vals:
            continue
        mean, lo, hi, n, npat = cluster_bootstrap_mean(vals, cl, n_boot)
        mz = cluster_bootstrap_mean(gz, cl, n_boot)
        mf = cluster_bootstrap_mean(gf, cl, n_boot)
        closed = (-mean / mz[0] * 100) if mz[0] < -1e-9 else np.nan
        out.append(dict(set=s, reference=ref, **FP.classify_set(s), n_contours=n, n_patients=npat,
                        gap_zs=mz[0], gap_zs_lo=mz[1], gap_zs_hi=mz[2],
                        gap_ft=mf[0], gap_ft_lo=mf[1], gap_ft_hi=mf[2],
                        delta_gap=mean, delta_gap_lo=lo, delta_gap_hi=hi,
                        gap_closed_pct=closed, p=patient_wilcoxon(vals, cl)))
    for r, q in zip(out, holm([r["p"] for r in out])):
        r["p_holm"] = q
    return out


def cell_grid(contours, n_boot):
    out = []
    for lang_seen in (True, False):
        for wording_seen in (True, False):
            rr = [r for r in contours if FP.classify_set(r["set"])["language_seen"] == lang_seen
                  and FP.classify_set(r["set"])["wording_seen"] == wording_seen]
            if not rr:
                continue
            cl = [r["case"] for r in rr]
            mean, lo, hi, n, npat = cluster_bootstrap_mean(_col(rr, "delta_dice"), cl, n_boot)
            out.append(dict(language=("seen" if lang_seen else "unseen"),
                            wording=("seen" if wording_seen else "unseen"),
                            sets="+".join(sorted({r["set"] for r in rr}, key=_set_order)),
                            n_contours=n, n_patients=npat, zs_dice=_nanmean(_col(rr, "zs_dice")),
                            ft_dice=_nanmean(_col(rr, "ft_dice")), delta_dice=mean,
                            delta_dice_lo=lo, delta_dice_hi=hi, p=patient_wilcoxon(_col(rr, "delta_dice"), cl)))
    return out


def per_oar(contours, n_boot):
    out = []
    for s in sorted({r["set"] for r in contours}, key=_set_order):
        rows = []
        for st in sorted({r["structure"] for r in contours if r["set"] == s}):
            rr = [r for r in contours if r["set"] == s and r["structure"] == st]
            cl = [r["case"] for r in rr]
            mean, lo, hi, n, _ = cluster_bootstrap_mean(_col(rr, "delta_dice"), cl, n_boot)
            rows.append(dict(set=s, structure=st, n=n, zs_dice=_nanmean(_col(rr, "zs_dice")),
                             ft_dice=_nanmean(_col(rr, "ft_dice")), delta_dice=mean, delta_lo=lo,
                             delta_hi=hi, zs_fail_rate=float(np.mean(_col(rr, "zs_dice") < A["fail_dice"])),
                             ft_fail_rate=float(np.mean(_col(rr, "ft_dice") < A["fail_dice"])),
                             zs_empty_rate=_nanmean(_col(rr, "zs_empty")),
                             ft_empty_rate=_nanmean(_col(rr, "ft_empty")),
                             p=patient_wilcoxon(_col(rr, "delta_dice"), cl)))
        for r, q in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = q
        out += rows
    return out


def retention(contours_by_cohort, n_boot, margin=A["noninferiority_margin"], skip=("tum",)):
    out = []
    for cohort, contours in contours_by_cohort.items():
        if cohort in skip or cohort.endswith("_negatives"):     # trained as empty: negative_transfer, not retention
            continue
        for s in sorted({r["set"] for r in contours}, key=_set_order):
            rr = [r for r in contours if r["set"] == s]
            cl = [r["case"] for r in rr]
            mean, lo, hi, n, npat = cluster_bootstrap_mean(_col(rr, "delta_dice"), cl, n_boot)
            out.append(dict(cohort=cohort, set=s, n_contours=n, n_patients=npat,
                            n_adapters=int(np.nanmax([r["n_ft"] for r in rr])) if rr else 0,
                            zs_dice=_nanmean(_col(rr, "zs_dice")), ft_dice=_nanmean(_col(rr, "ft_dice")),
                            delta_dice=mean, delta_lo=lo, delta_hi=hi, margin=margin,
                            noninferior=bool(np.isfinite(lo) and lo > -margin),
                            p=patient_wilcoxon(_col(rr, "delta_dice"), cl)))
    return out


def translate_comparator(contours, n_boot):
    """ft with a non-English prompt vs zs with the English prompt of the same wording."""
    by = {(r["case"], r["structure"], r["set"]): r for r in contours}
    out = []
    for s in sorted({r["set"] for r in contours}, key=_set_order):
        ref = FP.reference_set_for(s)
        if ref == s:
            continue
        d, cl = [], []
        for (case, st, ss), r in by.items():
            if ss == s and (case, st, ref) in by:
                d.append(r["ft_dice"] - by[(case, st, ref)]["zs_dice"])
                cl.append(case)
        if not d:
            continue
        mean, lo, hi, n, npat = cluster_bootstrap_mean(d, cl, n_boot)
        out.append(dict(set=s, compared_with=f"zero-shot {ref}", **FP.classify_set(s), n_contours=n,
                        n_patients=npat, delta_dice=mean, delta_lo=lo, delta_hi=hi, p=patient_wilcoxon(d, cl)))
    for r, q in zip(out, holm([r["p"] for r in out])):
        r["p_holm"] = q
    return out


def selfcheck(contours, n_boot=2000):
    out = []
    for s in sorted({r["set"] for r in contours}, key=_set_order):
        if FP.reference_set_for(s) == s:
            continue
        rr = [r for r in contours if r["set"] == s and np.isfinite(r["zs_agree"]) and np.isfinite(r["ft_agree"])]
        if not rr:
            continue
        cl = [r["case"] for r in rr]
        row = dict(set=s, n_contours=len(rr), n_patients=len(set(cl)))
        for m in ("zs", "ft"):
            y = _col(rr, f"{m}_dice") < A["fail_dice"]
            sc = 1 - _col(rr, f"{m}_agree")
            v, lo, hi = cluster_bootstrap_auroc(sc, y, cl, n_boot)
            row.update({f"{m}_failures": int(y.sum()), f"{m}_auroc": v, f"{m}_auroc_lo": lo,
                        f"{m}_auroc_hi": hi})
        out.append(row)
    return out


def training_summary(runs):
    out = []
    for name, cfg in runs.items():
        rows = [r for r in FC.read_rows(Path(cfg["dir"]) / "train_log.csv") if r.get("kind") == "val"]
        if not rows:
            continue
        d = [(_num(r["iter"]), _num(r["val_dice"])) for r in rows]
        before = d[0][1] if d[0][0] == 0 else np.nan
        after = [x for x in d if x[0] > 0]
        best = max(after, key=lambda x: x[1]) if after else (np.nan, np.nan)
        out.append(dict(run=name, fold=cfg.get("fold"), seed=cfg.get("seed"), lr=cfg.get("lr"),
                        n_train=len(cfg.get("split", {}).get("train", [])), k=cfg.get("n_train", 0),
                        tag=cfg.get("tag", ""), val_dice_before=before, best_iter=best[0], val_dice_best=best[1],
                        val_dice_final=after[-1][1] if after else np.nan,
                        train_hours=cfg.get("train_hours", ""), lora_params=cfg.get("params", {}).get("lora_params")))
    return out


def per_run_test(runs, root, select, cohort="tum"):
    """Mean test Dice per prompt set for each selected run (fold-0 seeds, learning curve)."""
    zs = {(r["case"], r["structure"], r["set"]): _num(r["dice"]) for r in load_zs(root, cohort)}
    out = []
    for name, cfg in runs.items():
        if not select(cfg):
            continue
        rows = _keep(FC.read_rows(Path(cfg["dir"]) / "eval" / cohort / "results.csv"), cohort)
        for s in sorted({r["set"] for r in rows}, key=_set_order):
            rr = [r for r in rows if r["set"] == s]
            d = np.array([_num(r["dice"]) for r in rr])
            z = np.array([zs.get((r["case"], r["structure"], s), np.nan) for r in rr])
            out.append(dict(run=name, fold=cfg["fold"], seed=cfg["seed"], k=cfg.get("n_train", 0),
                            n_train=len(cfg["split"]["train"]), set=s, n_contours=len(rr),
                            ft_dice=_nanmean(d), zs_dice=_nanmean(z), delta_dice=_nanmean(d - z)))
    return out


def compare_benchmark(root, cohort, bench, out_dir):
    """Zero-shot Dice here vs the benchmark's exp_n2 results.csv (same case, OAR, language, level)."""
    zs = load_zs(root, cohort)
    if not zs:
        FC.die(f"no zero-shot results for cohort {cohort}")
    rows, missing = [], 0
    for code in sorted({r["language"] for r in zs if r["language"] != C.TG263}):
        f = Path(bench) / f"exp_n2_{code.lower()}" / "results.csv"
        if not f.exists():
            FC.log(f"benchmark file not found: {f}")
            continue
        b = {(r["case"], r["structure"], r["level"]): _num(r.get("dice")) for r in FC.read_rows(f)}
        for r in zs:
            if r["language"] != code:
                continue
            k = (r["case"], r["structure"], r["level"])
            if k not in b:
                missing += 1
                continue
            rows.append(dict(case=r["case"], structure=r["structure"], set=r["set"], dice_here=_num(r["dice"]),
                             dice_benchmark=b[k], abs_diff=abs(_num(r["dice"]) - b[k])))
    if not rows:
        FC.die("no contour in common with the benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: -r["abs_diff"])
    FC.write_rows(out_dir / f"benchmark_check_{cohort}.csv", rows)
    d = np.array([r["abs_diff"] for r in rows])
    FC.log(f"zero-shot vs benchmark, {len(rows)} contours ({missing} not in the benchmark): "
           f"identical (|diff| < 1e-3) {np.mean(d < 1e-3) * 100:.1f} %, max |diff| {d.max():.4f}, "
           f"mean |diff| {d.mean():.5f}. Worst: {rows[0]['case']} {rows[0]['structure']} {rows[0]['set']}")
    return rows


# =============================================================================
# everything
# =============================================================================

def negative_prompt_structures(rows):
    """Structures whose prompt in some set is one of the training negatives (ft_config.OUTSIDE_FOV_NEGATIVES), e.g.
    Kidney_L ('left kidney', 'linke Niere'). Fine-tuning taught the model to return nothing for these texts (on H&N
    CTs), so on a cohort that contains the organ a drop is expected by design: they are analysed apart."""
    neg = trained_negative_texts()
    return sorted({r["structure"] for r in rows if (r.get("prompt") or "").lower() in neg})


def trained_negative_texts():
    """The negative prompts actually used in training (the training languages only), lowercase."""
    return {p.lower() for lang in C.TRAIN_LANGUAGES for p in C.OUTSIDE_FOV_NEGATIVES.get(lang, ())}


def negative_transfer(neg, control, n_boot, ci=A["ci"]):
    """Does 'organ -> empty', learned with negative prompts on H&N CTs, carry over to CTs that contain the organ?
    neg: contour rows of the OARs prompted with a training negative (e.g. kidneys on pelvic CTs), with the flag
    'trained_negative' (this exact text was a training negative); control: the other OARs of the same cohort.
    Rows: one per prompt set, plus two pooled rows ('exact training negative' = the EN/DE names that were trained
    as empty; 'same organ, other wording or language' = sentences, other languages, TG-263 names). Columns: zero-shot
    and fine-tuned Dice, change with patient-bootstrap CI, share of empty masks before / after, and the excess
    change = kidney change minus the change of the control OARs in the same patients (within-patient control),
    with CI, Wilcoxon on patient means and Holm over the prompt sets."""
    out = []
    ctrl = {}
    for r in control:
        ctrl.setdefault((r["case"], r["set"]), []).append(r["delta_dice"])

    def row(label, rr, kind):
        cl = [r["case"] for r in rr]
        mean, lo, hi, n, npat = cluster_bootstrap_mean(_col(rr, "delta_dice"), cl, n_boot)
        per_pat = {}
        for r in rr:
            c = ctrl.get((r["case"], r["set"]))
            if c and np.isfinite(r["delta_dice"]):
                per_pat.setdefault(r["case"], []).append(r["delta_dice"] - _nanmean(c))
        ex = [float(np.mean(v)) for v in per_pat.values()]
        exc = list(per_pat)
        emean, elo, ehi, _, _ = cluster_bootstrap_mean(ex, exc, n_boot) if ex else (np.nan,) * 5
        return dict(row=label, kind=kind, sets=",".join(sorted({r["set"] for r in rr}, key=_set_order)),
                    structures=",".join(sorted({r["structure"] for r in rr})), n_contours=n, n_patients=npat,
                    trained_negative=all(r.get("trained_negative") for r in rr),
                    zs_dice=_nanmean(_col(rr, "zs_dice")), ft_dice=_nanmean(_col(rr, "ft_dice")),
                    delta_dice=mean, delta_lo=lo, delta_hi=hi,
                    zs_empty_rate=_nanmean(_col(rr, "zs_empty")), ft_empty_rate=_nanmean(_col(rr, "ft_empty")),
                    excess_delta=emean, excess_lo=elo, excess_hi=ehi, n_patients_control=len(ex),
                    p_excess=patient_wilcoxon(ex, exc) if ex else np.nan)

    exact = [r for r in neg if r.get("trained_negative")]
    other = [r for r in neg if not r.get("trained_negative")]
    if exact:
        out.append(row("exact training negative", exact, "pooled"))
    if other:
        out.append(row("same organ, other wording or language", other, "pooled"))
    per_set = [row(s, [r for r in neg if r["set"] == s], "set")
               for s in sorted({r["set"] for r in neg}, key=_set_order)]
    for r, p in zip(per_set, holm([r["p_excess"] for r in per_set])):
        r["p_excess_holm"] = p
    return out + per_set


# =============================================================================
# external cohorts (e.g. TUM pelvis): the full picture and a written report
# =============================================================================

def by_group(contours, groups, n_boot, margin=A["noninferiority_margin"]):
    """ft - zs per patient group (e.g. tumour site), pooled over OARs and prompt sets, and for the EN name."""
    out = []
    for g in sorted({groups.get(r["case"], "other") for r in contours}):
        for label, sel in (("all prompt sets", None), ("EN_C2", "EN_C2")):
            rr = [r for r in contours if groups.get(r["case"], "other") == g and (sel is None or r["set"] == sel)]
            if not rr:
                continue
            cl = [r["case"] for r in rr]
            mean, lo, hi, n, npat = cluster_bootstrap_mean(_col(rr, "delta_dice"), cl, n_boot)
            out.append(dict(group=g, sets=label, n_contours=n, n_patients=npat,
                            zs_dice=_nanmean(_col(rr, "zs_dice")), ft_dice=_nanmean(_col(rr, "ft_dice")),
                            delta_dice=mean, delta_lo=lo, delta_hi=hi,
                            noninferior=bool(np.isfinite(lo) and lo > -margin),
                            p=patient_wilcoxon(_col(rr, "delta_dice"), cl)))
    return out


def per_oar_pooled(contours, n_boot):
    """ft - zs per OAR, pooled over the prompt sets (Holm over OARs)."""
    rows = []
    for st in sorted({r["structure"] for r in contours}):
        rr = [r for r in contours if r["structure"] == st]
        cl = [r["case"] for r in rr]
        mean, lo, hi, n, npat = cluster_bootstrap_mean(_col(rr, "delta_dice"), cl, n_boot)
        rows.append(dict(structure=st, n=n, n_patients=npat, zs_dice=_nanmean(_col(rr, "zs_dice")),
                         ft_dice=_nanmean(_col(rr, "ft_dice")), delta_dice=mean, delta_lo=lo, delta_hi=hi,
                         zs_fail_rate=float(np.mean(_col(rr, "zs_dice") < A["fail_dice"])),
                         ft_fail_rate=float(np.mean(_col(rr, "ft_dice") < A["fail_dice"])),
                         p=patient_wilcoxon(_col(rr, "delta_dice"), cl)))
    for r, q in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = q
    return rows


def by_adapter(zs_rows, ft_rows, n_boot, exclude=()):
    """ft - zs per fold adapter (pooled over OARs and prompt sets): are the 5 adapters consistent?"""
    zs = {(r["case"], r["structure"], r["set"]): _num(r.get("dice")) for r in zs_rows}
    per = {}
    for r in ft_rows:
        k = (r["case"], r["structure"], r["set"])
        if k in zs and r["structure"] not in exclude:
            per.setdefault(r.get("run", "?"), []).append((r["case"], _num(r.get("dice")) - zs[k]))
    out = []
    for run, v in sorted(per.items()):
        mean, lo, hi, n, npat = cluster_bootstrap_mean([d for _, d in v], [c for c, _ in v], n_boot)
        out.append(dict(run=run, n_contours=n, n_patients=npat, delta_dice=mean, delta_lo=lo, delta_hi=hi))
    return out


def _ci_words(m, lo, hi, unit="Dice", nd=3):
    if not np.isfinite(m):
        return "not estimable"
    s = f"{m:+.{nd}f} {unit} [95% CI {lo:+.{nd}f}, {hi:+.{nd}f}]"
    if lo > 0:
        return s + " (an increase)"
    if hi < 0:
        return s + " (a decrease)"
    return s + " (no clear change: the CI includes 0)"


def cohort_report(co, tables, out, margin=A["noninferiority_margin"]):
    """report_<cohort>.md: what fine-tuning on TUM H&N did to an external cohort, in numbers and words."""
    ct = tables["contours"].get(co, [])
    ret = [r for r in tables.get("retention", []) if r["cohort"] == co]
    ext = tables.get("external", {}).get(co, {})
    L = [f"# Fine-tuned (TUM head and neck) vs zero-shot VoxTell on `{co}`", ""]
    npat = len({r["case"] for r in ct})
    nneg = len({r["case"] for r in tables["contours"].get(f"{co}_negatives", [])})
    L += [f"{npat} patients, {len(ct)} contour × prompt-set pairs, OARs: "
          f"{', '.join(sorted({r['structure'] for r in ct}))}. Fine-tuned = mean of the "
          f"{max([r['n_ft'] for r in ct] or [0])} fold adapters per contour; change = fine-tuned − zero-shot Dice "
          f"of the same contour; 95% CIs by patient bootstrap."]
    if ext.get("excluded"):
        L.append(f"Left out (patient scope): {ext['excluded']} zero-shot rows.")
    bc = ext.get("benchmark")
    if bc:
        L.append(f"Zero-shot here vs the benchmark run: {bc['n']} contours, identical (|ΔDice| < 0.001) in "
                 f"{bc['identical_pct']:.1f}%, max |Δ| {bc['max']:.4f}. "
                 + ("The prediction paths agree." if bc["identical_pct"] > 99 else
                    "CHECK: the prediction paths differ (see benchmark_check).")) 
    # 1 retention
    L += ["", "## 1 Retention (forgetting check)", "",
          f"Non-inferior when the lower CI bound of the change is above −{margin} Dice.", "",
          "| prompt set | zero-shot | fine-tuned | change [95% CI] | non-inferior |", "|---|---|---|---|---|"]
    L += [f"| {r['set']} | {r['zs_dice']:.3f} | {r['ft_dice']:.3f} | {r['delta_dice']:+.3f} "
          f"[{r['delta_lo']:+.3f}, {r['delta_hi']:+.3f}] | {'yes' if r['noninferior'] else 'NO'} |" for r in ret]
    pooled = ext.get("pooled")
    if pooled:
        L += ["", f"Pooled over all prompt sets: {_ci_words(pooled['delta_dice'], pooled['delta_lo'], pooled['delta_hi'])}."]
    k = sum(r["noninferior"] for r in ret)
    L.append(f"Non-inferior in {k} of {len(ret)} prompt sets"
             + ("." if k == len(ret) else f"; not shown for {', '.join(r['set'] for r in ret if not r['noninferior'])}."))
    # 2 per OAR
    po = ext.get("per_oar_pooled", [])
    if po:
        L += ["", "## 2 Per OAR (pooled over prompt sets)", "",
              "| OAR | n | zero-shot | fine-tuned | change [95% CI] | failures (Dice < 0.5) zs → ft |",
              "|---|---|---|---|---|---|"]
        L += [f"| {r['structure']} | {r['n']} | {r['zs_dice']:.3f} | {r['ft_dice']:.3f} | {r['delta_dice']:+.3f} "
              f"[{r['delta_lo']:+.3f}, {r['delta_hi']:+.3f}] | {r['zs_fail_rate']:.0%} → {r['ft_fail_rate']:.0%} |"
              for r in po]
        worst = min(po, key=lambda r: r["delta_dice"])
        best = max(po, key=lambda r: r["delta_dice"])
        L.append(f"Largest decrease: {worst['structure']} ({worst['delta_dice']:+.3f}); "
                 + (f"largest increase: {best['structure']} ({best['delta_dice']:+.3f})" if best["delta_dice"] > 0
                    else f"no OAR improved (smallest decrease: {best['structure']}, {best['delta_dice']:+.3f})")
                 + f". Per OAR and prompt set: per_oar_{co}.csv, fig3.")
    # 3 language gap
    gap = ext.get("language_gap", [])
    if gap:
        L += ["", "## 3 Gap to English on this anatomy", "",
              "Does fine-tuning on head-and-neck CTs with EN + DE names change the gap between a prompt set and the "
              "English prompt of the same wording on this cohort?", "",
              "| prompt set | gap zero-shot | gap fine-tuned | change of the gap [95% CI] | Holm p |", "|---|---|---|---|---|"]
        L += [f"| {r['set']} | {r['gap_zs']:+.3f} | {r['gap_ft']:+.3f} | {r['delta_gap']:+.3f} "
              f"[{r['delta_gap_lo']:+.3f}, {r['delta_gap_hi']:+.3f}] | {r['p_holm']:.3g} |" for r in gap]
    grid = ext.get("grid", [])
    if grid:
        L += ["", "Seen / unseen in training (language: EN, DE; wording: canonical name):", ""]
        L += [f"- {r['language']} language, {r['wording']} wording ({r['sets']}): "
              f"{_ci_words(r['delta_dice'], r['delta_dice_lo'], r['delta_dice_hi'])}" for r in grid]
    # 4 negatives
    nt = tables.get("negative_transfer", {}).get(co, [])
    if nt:
        ex = next((r for r in nt if r["row"] == "exact training negative"), None)
        ot = next((r for r in nt if r["row"] == "same organ, other wording or language"), None)
        L += ["", f"## 4 Organs trained as 'empty' ({', '.join(sorted({s for r in nt for s in r['structures'].split(',')}))})", "",
              "Their English and German names were negative prompts during fine-tuning (must return nothing on "
              f"head-and-neck CTs). Here they are present ({nneg} patients). Does 'organ → empty' carry over?", "",
              "| prompts | zero-shot | fine-tuned | empty zs → ft | change beyond the other OARs [95% CI] |",
              "|---|---|---|---|---|"]
        L += [f"| {r['row']} | {r['zs_dice']:.3f} | {r['ft_dice']:.3f} | {r['zs_empty_rate']:.0%} → "
              f"{r['ft_empty_rate']:.0%} | {r['excess_delta']:+.3f} [{r['excess_lo']:+.3f}, {r['excess_hi']:+.3f}] |"
              for r in nt]
        if ex:
            L.append("")
            L.append(f"Exact trained texts: {_ci_words(ex['excess_delta'], ex['excess_lo'], ex['excess_hi'])} beyond "
                     f"the other OARs; empty masks {ex['zs_empty_rate']:.0%} → {ex['ft_empty_rate']:.0%}.")
        if ot:
            gen = np.isfinite(ot["excess_hi"]) and ot["excess_hi"] < 0
            L.append(f"Same organ in other words or languages: "
                     f"{_ci_words(ot['excess_delta'], ot['excess_lo'], ot['excess_hi'])}: "
                     + ("the suppression reaches beyond the trained strings to the organ itself."
                        if gen else "no clear suppression beyond the trained strings."))
    # 5 self-check
    sc = ext.get("selfcheck", [])
    if sc:
        L += ["", "## 5 Cross-lingual self-check on this cohort", "",
              "AUROC of 1 − agreement with the English contour for failures (Dice < 0.5).", "",
              "| prompt set | failures zs / ft | AUROC zero-shot | AUROC fine-tuned |", "|---|---|---|---|"]
        f = lambda v, lo, hi: "–" if not np.isfinite(v) else f"{v:.2f} [{lo:.2f}, {hi:.2f}]"  # noqa: E731
        L += [f"| {r['set']} | {r['zs_failures']} / {r['ft_failures']} | {f(r['zs_auroc'], r['zs_auroc_lo'], r['zs_auroc_hi'])} "
              f"| {f(r['ft_auroc'], r['ft_auroc_lo'], r['ft_auroc_hi'])} |" for r in sc]
    # 6 groups, adapters
    bg = ext.get("by_group", [])
    if bg:
        L += ["", "## 6 By patient group", "", "| group | prompts | patients | change [95% CI] | non-inferior |",
              "|---|---|---|---|---|"]
        L += [f"| {r['group']} | {r['sets']} | {r['n_patients']} | {r['delta_dice']:+.3f} [{r['delta_lo']:+.3f}, "
              f"{r['delta_hi']:+.3f}] | {'yes' if r['noninferior'] else 'NO'} |" for r in bg]
    ba = ext.get("by_adapter", [])
    if ba:
        d = [r["delta_dice"] for r in ba]
        L += ["", "## 7 Consistency of the fold adapters", "",
              "| adapter | change [95% CI] |", "|---|---|"]
        L += [f"| {r['run']} | {r['delta_dice']:+.3f} [{r['delta_lo']:+.3f}, {r['delta_hi']:+.3f}] |" for r in ba]
        L.append(f"Range over adapters: {min(d):+.3f} to {max(d):+.3f} Dice.")
    figs = sorted(p.name for p in Path(out).glob(f"fig*{co}*.png")) + \
        [n for n in ("fig2_delta_by_set.png",) if (Path(out) / n).exists()]
    if figs:
        L += ["", "## Figures (captions: figure_captions.md)", ""] + [f"- {n}" for n in figs]
    (Path(out) / f"report_{co}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return Path(out) / f"report_{co}.md"


def run_all(root, out=None, cohorts=None, main_seed=0, n_boot=A["n_boot"], figures=True, exclude_pairs=None,
            negatives_apart=True, groups=None):
    """exclude_pairs: {cohort: {(case, structure)}} left out (e.g. the pelvic patient scope: penile bulb outside
    the prostate patients, rectum of rectal-cancer patients). negatives_apart: structures prompted with a training
    negative (negative_prompt_structures) go to their own cohort '<cohort>_negatives' (tables, retention, figures)."""
    exclude_pairs = exclude_pairs or {}
    groups = groups or {}                            # {cohort: {case: group label}} (e.g. tumour site)
    root = Path(root)
    out = Path(out) if out else root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(root)
    if not runs:
        FC.die(f"no runs in {root / 'runs'}")
    lr = main_lr(root, runs)
    main = [n for n, c in runs.items() if is_main(c, lr, main_seed)]
    FC.log(f"{len(runs)} runs; main analysis: LR {lr:g}, seed {main_seed}: {', '.join(main) or 'none'}")
    cohorts = cohorts or cohorts_in(root, runs)
    tables = dict(runs=runs, main_runs=main, lr=lr)
    for co, ex in EXCLUDE_CASES.items():
        if ex:
            FC.log(f"cohort {co}: {len(ex)} cases left out of every analysis (--exclude-cases)")

    contours = {}
    for co in cohorts:
        zs = load_zs(root, co)
        ft = load_ft(runs, co, lambda c: is_main(c, lr, main_seed))
        if not zs or not ft:
            FC.log(f"cohort {co}: {'no zero-shot results' if not zs else 'no fine-tuned results'}, skipped")
            continue
        excl = exclude_pairs.get(co, set())
        if excl:
            n0 = len(zs)
            zs = [r for r in zs if (r["case"], r["structure"]) not in excl]
            ft = [r for r in ft if (r["case"], r["structure"]) not in excl]
            FC.log(f"cohort {co}: {n0 - len(zs)} zero-shot rows outside the patient scope left out")
            tables.setdefault("external", {}).setdefault(co, {})["excluded"] = n0 - len(zs)
        ct = contour_table(zs, ft)
        prompt_of = {(r["case"], r["structure"], r["set"]): (r.get("prompt") or "").lower() for r in zs}
        negs = trained_negative_texts()
        for r in ct:
            r["trained_negative"] = int(prompt_of.get((r["case"], r["structure"], r["set"]), "") in negs)
        if co == "tum":
            dup = {}
            for r in ft:
                k = (r["case"], r["structure"], r["set"])
                dup[k] = dup.get(k, 0) + 1
            if any(v > 1 for v in dup.values()):
                FC.die("TUM: a contour has predictions from several main runs; a case was in two test folds?")
        apart = negative_prompt_structures(zs) if negatives_apart and co != "tum" else []
        parts = {co: [r for r in ct if r["structure"] not in apart]}
        if apart:
            parts[f"{co}_negatives"] = [r for r in ct if r["structure"] in apart]
            FC.log(f"cohort {co}: {', '.join(apart)} were negative prompts in training -> analysed apart as "
                   f"{co}_negatives")
        if co != "tum" and parts[co]:                  # external cohort: the full picture
            e = tables.setdefault("external", {}).setdefault(co, {})
            part = parts[co]
            cl = [r["case"] for r in part]
            m, lo, hi, n, npat = cluster_bootstrap_mean(_col(part, "delta_dice"), cl, n_boot)
            e["pooled"] = dict(delta_dice=m, delta_lo=lo, delta_hi=hi, n=n, n_patients=npat)
            e["per_oar_pooled"] = per_oar_pooled(part, n_boot)
            e["language_gap"] = primary_gap(part, n_boot)
            e["grid"] = cell_grid(part, n_boot)
            e["selfcheck"] = selfcheck(part, min(n_boot, 2000))
            e["by_adapter"] = by_adapter(zs, ft, min(n_boot, 2000), exclude=apart)
            for name, rows in (("language_gap", e["language_gap"]), ("cell_grid", e["grid"]),
                               ("selfcheck", e["selfcheck"]), ("by_adapter", e["by_adapter"]),
                               ("per_oar_pooled", e["per_oar_pooled"])):
                FC.write_rows(out / f"{name}_{co}.csv", rows)
            if groups.get(co):
                e["by_group"] = by_group(part, groups[co], n_boot)
                FC.write_rows(out / f"by_group_{co}.csv", e["by_group"])
            bc = FC.read_rows(out / f"benchmark_check_{co}.csv") or \
                FC.read_rows(root / "analysis" / f"benchmark_check_{co}.csv")
            if bc:
                d = np.array([_num(r["abs_diff"]) for r in bc])
                e["benchmark"] = dict(n=len(d), identical_pct=float(np.mean(d < 1e-3) * 100), max=float(np.nanmax(d)))
        if apart and parts[co] and parts[f"{co}_negatives"]:
            nt = negative_transfer(parts[f"{co}_negatives"], parts[co], n_boot)
            tables.setdefault("negative_transfer", {})[co] = nt
            FC.write_rows(out / f"negative_transfer_{co}.csv", nt)
            for r in nt[:2]:
                FC.log(f"  {co} {r['row']}: Dice {r['zs_dice']:.3f} -> {r['ft_dice']:.3f}, empty "
                       f"{r['zs_empty_rate']:.0%} -> {r['ft_empty_rate']:.0%}, excess vs other OARs "
                       f"{r['excess_delta']:+.3f} [{r['excess_lo']:+.3f}, {r['excess_hi']:+.3f}]")
        for name, part in parts.items():
            if not part:
                continue
            contours[name] = part
            FC.write_rows(out / f"contours_{name}.csv", part)
            FC.write_rows(out / f"delta_by_set_{name}.csv", delta_by_set(part, n_boot))
            FC.write_rows(out / f"per_oar_{name}.csv", per_oar(part, n_boot))
            FC.write_rows(out / f"surface_by_set_{name}.csv", surface_by_set(part, n_boot))
            FC.log(f"cohort {name}: {len(part)} contour x prompt pairs, {len({r['case'] for r in part})} patients")
    tables["contours"] = contours

    if "tum" in contours:
        ct = contours["tum"]
        tables["primary"] = primary_gap(ct, n_boot)
        FC.write_rows(out / "primary_gap.csv", tables["primary"])
        tables["grid"] = cell_grid(ct, n_boot)
        FC.write_rows(out / "cell_grid.csv", tables["grid"])
        tables["translate"] = translate_comparator(ct, n_boot)
        FC.write_rows(out / "translate_comparator.csv", tables["translate"])
        tables["selfcheck"] = selfcheck(ct, min(n_boot, 2000))
        FC.write_rows(out / "selfcheck.csv", tables["selfcheck"])
        for r in tables["primary"]:
            FC.log(f"  {r['set']:6s} gap to {r['reference']}: zero-shot {r['gap_zs']:+.3f} -> fine-tuned "
                   f"{r['gap_ft']:+.3f}  (change {r['delta_gap']:+.3f} [{r['delta_gap_lo']:+.3f}, "
                   f"{r['delta_gap_hi']:+.3f}], Holm p {r['p_holm']:.3g})")
    tables["retention"] = retention(contours, n_boot)
    FC.write_rows(out / "retention.csv", tables["retention"])
    tables["training"] = training_summary(runs)
    FC.write_rows(out / "training_summary.csv", tables["training"])
    tables["seeds"] = per_run_test(runs, root, lambda c: c["fold"] == 0 and not c.get("n_train")
                                   and not c.get("tag") and lr is not None and abs(c["lr"] - lr) < 1e-12)
    FC.write_rows(out / "seeds.csv", tables["seeds"])
    tables["learning_curve"] = per_run_test(runs, root, lambda c: c["fold"] == 0 and c["seed"] == main_seed
                                            and not c.get("tag") and lr is not None and abs(c["lr"] - lr) < 1e-12)
    FC.write_rows(out / "learning_curve.csv", tables["learning_curve"])
    lrs = FC.read_rows(root / "lr_sanity.csv")
    if lrs:
        FC.write_rows(out / "lr_sanity.csv", lrs)
    if figures:
        import ft_viz as FV
        FV.make_all(tables, runs, out)
    for co in tables.get("external", {}):
        if co in contours:
            FC.log(f"report: {cohort_report(co, tables, out)}")
    FC.log(f"analysis written to {out}")
    return tables
