"""
ft_sensitivity.py -- sensitivity analysis with the terms that the reviewing clinicians prefer.

Post hoc analysis (addendum of 22 December 2026). The prompts as run stay the primary analysis: nothing under the
primary results root is changed. Inference only, with the released checkpoint and the five existing adapters.

  build    reads the table of alternatives (prompts/sensitivity_alternatives.csv) and writes, per variant
           ("preferred" = clinician-preferred terms, "latin" = optional Latin forms):
             <out>/<variant>/prompts_hn, prompts_pelvis   complete prompt folders in which only the listed OARs carry
                                                          the alternative text (read from the table, never retyped;
                                                          the "original" of every row must equal the prompt as run)
             <out>/<variant>/root                         a results root of its own: links to splits.json, lr_choice.json
                                                          and the five main adapters, a copy of the embedding cache
             <out>/manifest.csv                           the rows, their prompt sets and texts
  (the evaluations are run by `bash exp_ft/run_ft_cv.sh sens`, with the unchanged evaluation code)
  compare  joins alternative and primary results per contour and writes aggregates only:
             <out>/results/sensitivity_results.csv        one line per row, cohort and model (zero-shot, adapted)
             <out>/results/sensitivity_reproduction.csv   unchanged OARs of the new sets against the primary results
             <out>/results/sensitivity_sets.csv           the complete prompt sets with the alternative terms against
                                                          the sets as run and against English (descriptive summary,
                                                          added on 22 December 2026 after the addendum)

Per-contour values come from ft_analysis.contour_table (adapted: held-out-fold adapter in TUM head and neck, mean of
the five adapters elsewhere), statistics from ft_analysis (patient bootstrap, Wilcoxon signed-rank, Holm).

  python3 exp_ft/ft_sensitivity.py build   --csv ALT.csv --root $ROOT --out $SENS
  python3 exp_ft/ft_sensitivity.py compare --csv ALT.csv --root $ROOT --out $SENS \
      [--exclude-pairs tum_pelvis=@scope_pooled.txt] [--exclude-cases tum=@duplicates_hn.csv:all tum_pelvis=@duplicates_pelvis.csv:surplus]
"""
import argparse
import csv
import json
import os
import shutil
from pathlib import Path

VARIANTS = ("preferred", "latin")
STRUCTURE_ID = {"Bag_Bowel": "BowelBag", "Bowel": "BowelBag"}        # ids of the table -> keys of the prompt files
COHORTS = {"hn": ("tum", "hanseg"), "pelvis": ("tum_pelvis",)}
MARGIN = 0.02                                                        # the pre-specified margin of the study (Dice)
MIN_GAP = 0.02                                                       # smallest original gap for "share of gap closed"
N_BOOT = {"zs": 2000, "ft": 5000}                                    # as in the primary analysis
HOLM_COHORTS = ("tum", "tum_pelvis")


def die(msg):
    raise SystemExit(f"ft_sensitivity: {msg}")


def read_alternatives(path):
    """-> list of dicts for the rows to run, with variant, region, structure, set name."""
    out, seen = [], set()
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            act = r["action"].strip()
            if not act.startswith("TEST"):
                continue
            variant = "latin" if act.startswith("TEST (optional") else "preferred"
            region = "pelvis" if r["region"].strip().lower().startswith("pelvis") else "hn"
            sid = r["structure_id"].strip()
            sid = STRUCTURE_ID.get(sid, sid)
            lang, level = r["language"].strip().upper()[:2], r["level"].strip().upper()[:2]
            key = (variant, region, sid, lang, level)
            if key in seen:
                die(f"{r['id']}: a second alternative for {key}")
            seen.add(key)
            out.append(dict(id=r["id"].strip(), variant=variant, region=region, structure=sid, language=lang,
                            level=level, set=f"{lang}_{level}", original=r["original"].strip(),
                            alternative=r["alternative"].strip(),
                            low_priority=int("low priority" in act),
                            proposed_by=r.get("alternative_text_by", "").strip(), source=r.get("source", "").strip()))
    return out


# ============================================================================ build
def _link(src, dst):
    if dst.is_symlink() or dst.exists():
        return
    os.symlink(Path(src).resolve(), dst)


def cmd_build(a):
    import ft_analysis as FA
    import ft_config as C
    rows = read_alternatives(a.csv)
    root, out = Path(a.root), Path(a.out)
    src_dir = {"hn": Path(a.prompts_hn or C.PROMPT_DIR), "pelvis": Path(a.prompts_pelvis or C.PROMPT_DIR / "pelvis")}
    runs = FA.load_runs(root)
    lr = FA.main_lr(root, runs)
    main = sorted(n for n, c in runs.items() if FA.is_main(c, lr, 0))
    if len(main) != 5:
        die(f"expected the five main adapters under {root / 'runs'}, found {len(main)}")
    out.mkdir(parents=True, exist_ok=True)
    for v in VARIANTS:
        vrows = [r for r in rows if r["variant"] == v]
        if not vrows:
            continue
        for region in ("hn", "pelvis"):
            rr = [r for r in vrows if r["region"] == region]
            if not rr:
                continue
            dst = out / v / f"prompts_{region}"
            dst.mkdir(parents=True, exist_ok=True)
            for f in sorted(src_dir[region].iterdir()):
                if f.is_file():
                    shutil.copyfile(f, dst / f.name)
            for lang in sorted({r["language"] for r in rr}):
                f = dst / C.LANGUAGE_FILES[lang]
                data = json.loads(f.read_text(encoding="utf-8"))
                table = data.get("prompts", data)
                for r in (x for x in rr if x["language"] == lang):
                    run = table.get(r["structure"], {}).get(r["level"])
                    if run is None or run.strip() != r["original"]:
                        die(f"{r['id']}: 'original' in the table is not the prompt as run for "
                            f"{r['structure']} {r['set']} ({region})")
                    table[r["structure"]][r["level"]] = r["alternative"]
                data["note"] = (f"Sensitivity analysis, variant '{v}': alternative texts for "
                                f"{', '.join(x['id'] for x in rr if x['language'] == lang)}; all other prompts as run.")
                f.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            (out / v / f"sets_{region}.txt").write_text(",".join(sorted({r["set"] for r in rr})))
        sh = out / v / "root"                                  # results root of the variant
        (sh / "runs").mkdir(parents=True, exist_ok=True)
        for name in ("splits.json", "lr_choice.json"):
            if (root / name).exists():
                _link(root / name, sh / name)
        if (root / "text_embeddings.json").exists() and not (sh / "text_embeddings.json").exists():
            shutil.copyfile(root / "text_embeddings.json", sh / "text_embeddings.json")
        for n in main:
            (sh / "runs" / n).mkdir(exist_ok=True)
            for f in sorted(Path(runs[n]["dir"]).iterdir()):
                if f.is_file():
                    _link(f, sh / "runs" / n / f.name)
        print(f"variant {v}: {len(vrows)} rows; head and neck sets "
              f"{','.join(sorted({r['set'] for r in vrows if r['region'] == 'hn'})) or '-'}; pelvic sets "
              f"{','.join(sorted({r['set'] for r in vrows if r['region'] == 'pelvis'})) or '-'}")
    cols = ["id", "variant", "region", "structure", "set", "original", "alternative", "low_priority", "proposed_by",
            "source"]
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    (out / "main_runs.txt").write_text(",".join(main))
    print(f"{len(rows)} rows in {out / 'manifest.csv'}; adapters: {', '.join(main)}")


# ============================================================================ compare
def _exclusions(pairs_args, cases_args):
    pairs = {}
    for item in pairs_args or []:
        co, f = item.split("=", 1)
        s = set()
        for line in Path(f.lstrip("@")).read_text(encoding="utf-8").splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 2 and p[0] and p[0] != "case":
                s.add((p[0], p[1]))
        pairs[co] = s
    import ft_analysis as FA
    cases = FA.read_exclude_cases(cases_args)
    return pairs, cases


def _contours(root, cohort, pairs, cases):
    """{(case, structure, set): record} with the per-contour values of the primary analysis code."""
    import ft_analysis as FA
    runs = FA.load_runs(root)
    lr = FA.main_lr(root, runs)
    zs = FA.load_zs(root, cohort)
    ft = FA.load_ft(runs, cohort, lambda c: FA.is_main(c, lr, 0))
    keep = lambda r: (r["case"], r["structure"]) not in pairs and r["case"] not in cases          # noqa: E731
    ct = FA.contour_table([r for r in zs if keep(r)], [r for r in ft if keep(r)])
    return {(r["case"], r["structure"], r["set"]): r for r in ct}


def _fmt(x, nd=6):
    # six decimals for Dice values, so that a table that prints three decimals rounds once and not twice
    import numpy as np
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f"{x:.{nd}f}" if isinstance(x, float) else x)


def cmd_compare(a):
    import numpy as np
    import ft_analysis as FA
    rows = read_alternatives(a.csv)
    root, sens = Path(a.root), Path(a.out)
    out = sens / "results"
    out.mkdir(parents=True, exist_ok=True)
    pairs, excl_cases = _exclusions(a.exclude_pairs, a.exclude_cases)
    res, rep, sets = [], [], []
    for v in VARIANTS:
        vrows = [r for r in rows if r["variant"] == v]
        if not vrows or not (sens / v / "root").exists():
            continue
        for region, cohorts in COHORTS.items():
            rr = [r for r in vrows if r["region"] == region]
            for co in cohorts:
                if not rr or not (sens / v / "root" / "zeroshot" / co / "results.csv").exists():
                    continue
                prim = _contours(root, co, pairs.get(co, set()), excl_cases.get(co, set()))
                alt = _contours(sens / v / "root", co, pairs.get(co, set()), excl_cases.get(co, set()))
                changed = {(r["structure"], r["set"]) for r in rr}
                # ---- reproduction: unchanged OARs of the new sets against the primary results
                for st in sorted({r["set"] for r in rr}):
                    keys = [k for k in alt if k[2] == st and (k[1], st) not in changed and k in prim]
                    for m in ("zs", "ft"):
                        d = np.array([alt[k][f"{m}_dice"] - prim[k][f"{m}_dice"] for k in keys], float)
                        d = d[np.isfinite(d)]
                        if len(d):
                            rep.append(dict(variant=v, cohort=co, set=st, model=m, n_contours=len(d),
                                            mean_abs_diff=_fmt(float(np.abs(d).mean()), 5),
                                            max_abs_diff=_fmt(float(np.abs(d).max()), 5),
                                            share_within_0_001=_fmt(float((np.abs(d) <= 0.001).mean()), 4)))
                # ---- the alternatives
                for r in rr:
                    en = f"EN_{r['level']}"
                    cases = sorted(c for (c, s, st) in alt if s == r["structure"] and st == r["set"]
                                   and (c, s, st) in prim and (c, s, en) in prim)
                    if not cases:
                        continue
                    cl = np.array(cases)
                    for m in ("zs", "ft"):
                        g = lambda tab, st, col: np.array([tab[(c, r["structure"], st)][f"{m}_{col}"] for c in cases], float)  # noqa: E731
                        d_alt, d_or, d_en = g(alt, r["set"], "dice"), g(prim, r["set"], "dice"), g(prim, en, "dice")
                        nb = N_BOOT[m]
                        mean, lo, hi, n, n_pat = FA.cluster_bootstrap_mean(d_alt - d_or, cl, n_boot=nb)
                        fail_d = (d_alt < 0.5).astype(float) - (d_or < 0.5).astype(float)
                        _, flo, fhi, _, _ = FA.cluster_bootstrap_mean(fail_d, cl, n_boot=nb)
                        gap_or = float(np.nanmean(d_or - d_en))
                        gmean, glo, ghi, _, _ = FA.cluster_bootstrap_mean(d_alt - d_en, cl, n_boot=nb)
                        fin = lambda x: float(np.mean(x[np.isfinite(x)])) if np.isfinite(x).any() else float("nan")  # noqa: E731
                        res.append(dict(
                            id=r["id"], variant=v, cohort=co, model=m, structure=r["structure"], set=r["set"],
                            original=r["original"], alternative=r["alternative"], low_priority=r["low_priority"],
                            proposed_by=r["proposed_by"], n_patients=n_pat, n_contours=n,
                            dice_original=_fmt(float(np.nanmean(d_or))), dice_alternative=_fmt(float(np.nanmean(d_alt))),
                            delta_dice=_fmt(mean), delta_lo=_fmt(lo), delta_hi=_fmt(hi),
                            ci_excludes_zero=int(np.isfinite(lo) and (lo > 0 or hi < 0)),
                            within_margin=int(np.isfinite(lo) and lo > -MARGIN and hi < MARGIN),
                            p_wilcoxon=FA.patient_wilcoxon(d_alt - d_or, cl), p_holm="",
                            empty_pct_original=_fmt(100 * fin(g(prim, r["set"], "empty")), 1),
                            empty_pct_alternative=_fmt(100 * fin(g(alt, r["set"], "empty")), 1),
                            fail_pct_original=_fmt(100 * float((d_or < 0.5).mean()), 1),
                            fail_pct_alternative=_fmt(100 * float((d_alt < 0.5).mean()), 1),
                            delta_fail_pct=_fmt(100 * float(fail_d.mean()), 1), delta_fail_lo=_fmt(100 * flo, 1),
                            delta_fail_hi=_fmt(100 * fhi, 1),
                            nsd2_original=_fmt(fin(g(prim, r["set"], "nsd_2mm"))),
                            nsd2_alternative=_fmt(fin(g(alt, r["set"], "nsd_2mm"))),
                            hd95_original=_fmt(fin(g(prim, r["set"], "hd95_mm")), 1),
                            hd95_alternative=_fmt(fin(g(alt, r["set"], "hd95_mm")), 1),
                            dice_english=_fmt(float(np.nanmean(d_en))), gap_original=_fmt(gap_or),
                            gap_alternative=_fmt(gmean), gap_alt_lo=_fmt(glo), gap_alt_hi=_fmt(ghi),
                            gap_closed_pct=_fmt(100 * (1 - gmean / gap_or), 0) if gap_or <= -MIN_GAP else ""))
                # ---- the complete prompt sets with the alternative terms: what a language-level result becomes when
                # the listed OARs carry the alternative text (all OARs of the cohort; where names of the cohort were
                # negative prompts in training, also without those OARs, as in the primary adapted pelvic results)
                neg = set(FA.negative_prompt_structures(FA.load_zs(root, co))) if co != "tum" else set()
                for st in sorted({r["set"] for r in rr}):
                    en = f"EN_{st.split('_')[1]}"
                    for scope, drop in [("all", set())] + ([("without_training_negatives", neg)] if neg else []):
                        keys = sorted(k for k in alt if k[2] == st and k[1] not in drop and k in prim
                                      and (k[0], k[1], en) in prim)
                        if not keys:
                            continue
                        cl = np.array([k[0] for k in keys])
                        for m in ("zs", "ft"):
                            d_alt = np.array([alt[k][f"{m}_dice"] for k in keys], float)
                            d_or = np.array([prim[k][f"{m}_dice"] for k in keys], float)
                            d_en = np.array([prim[(k[0], k[1], en)][f"{m}_dice"] for k in keys], float)
                            nb = N_BOOT[m]
                            mean, lo, hi, n, n_pat = FA.cluster_bootstrap_mean(d_alt - d_or, cl, n_boot=nb)
                            g0, g0lo, g0hi, _, _ = FA.cluster_bootstrap_mean(d_or - d_en, cl, n_boot=nb)
                            g1, g1lo, g1hi, _, _ = FA.cluster_bootstrap_mean(d_alt - d_en, cl, n_boot=nb)
                            sets.append(dict(
                                variant=v, cohort=co, set=st, model=m, scope=scope,
                                n_oars=len({k[1] for k in keys}),
                                n_oars_changed=len({k[1] for k in keys if (k[1], st) in changed}),
                                n_patients=n_pat, n_contours=n,
                                dice_as_run=_fmt(float(np.nanmean(d_or))), dice_alternative=_fmt(float(np.nanmean(d_alt))),
                                delta_dice=_fmt(mean), delta_lo=_fmt(lo), delta_hi=_fmt(hi),
                                dice_english=_fmt(float(np.nanmean(d_en))),
                                gap_as_run=_fmt(g0), gap_as_run_lo=_fmt(g0lo), gap_as_run_hi=_fmt(g0hi),
                                gap_alternative=_fmt(g1), gap_alt_lo=_fmt(g1lo), gap_alt_hi=_fmt(g1hi),
                                gap_closed_pct=_fmt(100 * (1 - g1 / g0), 0) if g0 <= -MIN_GAP else "",
                                fail_pct_as_run=_fmt(100 * float((d_or < 0.5).mean()), 1),
                                fail_pct_alternative=_fmt(100 * float((d_alt < 0.5).mean()), 1)))
    fam = [i for i, r in enumerate(res) if r["variant"] == "preferred" and r["model"] == "zs" and r["cohort"] in HOLM_COHORTS]
    adj = FA.holm([res[i]["p_wilcoxon"] for i in fam])
    for i, p in zip(fam, adj):
        res[i]["p_holm"] = p
    for r in res:
        for k in ("p_wilcoxon", "p_holm"):
            r[k] = "" if r[k] == "" or not np.isfinite(r[k]) else f"{r[k]:.3g}"
    for name, data in (("sensitivity_results.csv", res), ("sensitivity_reproduction.csv", rep),
                       ("sensitivity_sets.csv", sets)):
        if data:
            with open(out / name, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(data[0]))
                w.writeheader(); w.writerows(data)
    note = []
    if excl_cases:
        note.append("cases left out: " + ", ".join(f"{co} {len(s)}" for co, s in excl_cases.items()))
    if pairs:
        note.append("patient scope: " + ", ".join(f"{co} {len(s)} pairs" for co, s in pairs.items()))
    print(f"{len(res)} result lines, {len(rep)} reproduction lines, {len(sets)} prompt-set lines -> {out}"
          + (" (" + "; ".join(note) + ")" if note else ""))
    worst = max((float(r["max_abs_diff"]) for r in rep), default=float("nan"))
    low = min((float(r["share_within_0_001"]) for r in rep), default=float("nan"))
    print(f"reproduction of unchanged OARs: largest Dice difference {worst:.4f}, smallest share within 0.001: {low:.3f}")
    for r in sets:
        if r["model"] == "zs" and r["scope"] == "all":
            print(f"  set {r['variant']:9s} {r['cohort']:10s} {r['set']}: {r['dice_as_run']} -> {r['dice_alternative']} "
                  f"(delta {r['delta_dice']} [{r['delta_lo']}, {r['delta_hi']}]); gap to English {r['gap_as_run']} -> "
                  f"{r['gap_alternative']} [{r['gap_alt_lo']}, {r['gap_alt_hi']}]")
    for r in res:
        if r["model"] == "zs" and r["cohort"] in HOLM_COHORTS and r["variant"] == "preferred":
            print(f"  {r['id']} {r['cohort']:10s} {r['structure']:15s} {r['set']}: {r['dice_original']} -> "
                  f"{r['dice_alternative']} (delta {r['delta_dice']} [{r['delta_lo']}, {r['delta_hi']}], n {r['n_patients']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("build", cmd_build), ("compare", cmd_compare)):
        s = sub.add_parser(name)
        s.add_argument("--csv", required=True, help="table of alternatives")
        s.add_argument("--root", required=True, help="primary results root (read only)")
        s.add_argument("--out", required=True, help="folder of the sensitivity analysis")
        if name == "build":
            s.add_argument("--prompts-hn", default=None)
            s.add_argument("--prompts-pelvis", default=None)
        else:
            s.add_argument("--exclude-pairs", nargs="*", default=[], help="COHORT=@file with case,structure lines")
            s.add_argument("--exclude-cases", nargs="*", default=[],
                           help="COHORT=@duplicates.csv:all|surplus (group,case; surplus keeps one case per group)")
        s.set_defaults(func=fn)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
