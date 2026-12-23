"""LoRA fine-tuning against translation to English, in all three cohorts (aggregates only, no patient data in the output).

"Versus translation" is the comparison that exp_ft/ft_analysis.py (translate_comparator) makes for TUM head and neck:
Dice of the fine-tuned model with a prompt minus Dice of the zero-shot model with the English prompt of the same wording
(TG-263 key: English name), paired per contour, patient-bootstrap 95% CI (5,000 resamples, seed 0), two-sided Wilcoxon
signed-rank test on patient means, Holm over the seven prompt sets of a cohort. The analysis code computes it for
TUM head and neck only. This script repeats it for HaN-Seg and TUM pelvis (added post hoc on 23 December 2026)
and checks that it reproduces translate_comparator.csv for TUM head and neck.

Reads   <analysis folder>/contours_{tum,hanseg,tum_pelvis}.csv (per-contour tables of `exp_ft.py analyse`, not public)
        and the gap tables of the same folder
Writes  figure_data_S_translate_first.csv and supplement_translate_first.tex into the output folder
Usage   VOXTELL_FT=<results root> OUT_DIR=<output folder> python exp_ft/make_translate_table.py
"""
import csv, os
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

A = Path(os.environ.get("VOXTELL_FT", "voxtell_ft")).expanduser() / "analysis"
OUT = Path(os.environ.get("OUT_DIR", ".")).expanduser()
SETS = ["DE_C2", "DE_C3", "ES_C2", "ES_C3", "FA_C2", "FA_C3", "TG263"]
NAME = {"DE_C2": "German name", "DE_C3": "German sentence", "ES_C2": r"Spanish name\textsuperscript{\dag}",
        "ES_C3": r"Spanish sentence\textsuperscript{\dag}", "FA_C2": r"Farsi name\textsuperscript{\dag}",
        "FA_C3": r"Farsi sentence\textsuperscript{\dag}", "TG263": "TG-263 key"}
COHORT = {"tum": "TUM head and neck", "hanseg": "HaN-Seg", "tum_pelvis": "TUM pelvis"}
GAP = {"tum": "primary_gap.csv", "hanseg": "language_gap_hanseg.csv", "tum_pelvis": "language_gap_tum_pelvis.csv"}


def ref(s):
    return "EN_C2" if s == "TG263" else "EN_" + s.split("_")[1]


def holm(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); order = np.argsort(p); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i])); out[i] = run
    return out


def boot(v, c, n_boot=5000, seed=0):
    v = np.asarray(v, float); keys, inv = np.unique(np.asarray(c), return_inverse=True)
    sums = np.bincount(inv, weights=v, minlength=len(keys)); cnts = np.bincount(inv, minlength=len(keys)).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(keys), size=(n_boot, len(keys)))
    b = sums[idx].sum(1) / cnts[idx].sum(1)
    return v.mean(), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)), len(v), len(keys)


def pat_wilcoxon(v, c):
    keys, inv = np.unique(np.asarray(c), return_inverse=True)
    m = np.bincount(inv, weights=np.asarray(v, float)) / np.bincount(inv)
    return float(wilcoxon(m, alternative="two-sided").pvalue)


rows = []
for co in COHORT:
    R = list(csv.DictReader(open(A / f"contours_{co}.csv", encoding="utf-8")))
    by = {(r["case"], r["structure"], r["set"]): r for r in R}
    part = []
    for s in SETS:
        d, cl = [], []
        for (case, st, ss), r in by.items():
            if ss == s and (case, st, ref(s)) in by:
                d.append(float(r["ft_dice"]) - float(by[(case, st, ref(s))]["zs_dice"])); cl.append(case)
        m, lo, hi, n, npat = boot(d, cl)
        part.append(dict(cohort=co, set=s, compared_with="zero-shot " + ref(s), n_contours=n, n_patients=npat, n_oars=len({k[1] for k in by}),
                         delta_dice=m, delta_lo=lo, delta_hi=hi, p=pat_wilcoxon(d, cl)))
    for r, q in zip(part, holm([r["p"] for r in part])):
        r["p_holm"] = float(q)
    g = {r["set"]: r for r in csv.DictReader(open(A / GAP[co], encoding="utf-8"))}
    for r in part:
        r.update(gap_ft=float(g[r["set"]]["gap_ft"]), gap_ft_lo=float(g[r["set"]]["gap_ft_lo"]), gap_ft_hi=float(g[r["set"]]["gap_ft_hi"]))
    rows += part

# the TUM lines must equal the file of the analysis code
T = {r["set"]: r for r in csv.DictReader(open(A / "translate_comparator.csv", encoding="utf-8"))}
worst = 0.0
for r in rows:
    if r["cohort"] == "tum":
        t = T[r["set"]]
        worst = max(worst, abs(r["delta_dice"] - float(t["delta_dice"])), abs(r["delta_lo"] - float(t["delta_lo"])), abs(r["delta_hi"] - float(t["delta_hi"])))
        assert abs(r["p_holm"] - float(t["p_holm"])) <= 1e-6 * max(float(t["p_holm"]), 1e-300) + 1e-300, (r["set"], r["p_holm"], t["p_holm"])
        assert r["n_contours"] == int(t["n_contours"]) and r["n_patients"] == int(t["n_patients"])
assert worst < 1e-9, worst
print(f"TUM head and neck reproduces translate_comparator.csv (largest difference {worst:.1e})")

cols = ["cohort", "set", "compared_with", "n_oars", "n_contours", "n_patients", "delta_dice", "delta_lo", "delta_hi", "p", "p_holm", "gap_ft", "gap_ft_lo", "gap_ft_hi"]
with open(OUT / "figure_data_S_translate_first.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for r in rows:
        w.writerow({k: (f"{r[k]:.6g}" if isinstance(r[k], float) else r[k]) for k in cols})

sg = lambda x: f"{x:+.3f}".replace("-", "$-$")
ci = lambda r, a, lo, hi: f"{sg(r[a])} [{sg(r[lo])}, {sg(r[hi])}]"
star = lambda r: "*" if r["p_holm"] < 0.05 else ""
by = {(r["cohort"], r["set"]): r for r in rows}
bodyA = [NAME[s] + " & " + " & ".join(ci(by[(co, s)], "delta_dice", "delta_lo", "delta_hi") + star(by[(co, s)]) for co in COHORT) + r" \\" for s in SETS]
bodyB = [NAME[s] + " & " + " & ".join(ci(by[(co, s)], "gap_ft", "gap_ft_lo", "gap_ft_hi") for co in COHORT) + r" \\" for s in SETS]
head = [r"\begin{table}[!tb]", r"\centering\footnotesize\setlength{\tabcolsep}{5pt}",
        r"\caption{LoRA fine-tuning compared with translation to English. (A) Dice of the fine-tuned model with the prompt of the row minus "
        r"Dice of the zero-shot model with the English prompt of the same wording (TG-263 key: English name), paired per contour, with its 95\% CI. "
        r"A positive value means that fine-tuning scored above translation. *: adjusted $p<0.05$ (two-sided Wilcoxon signed-rank test on patient means, "
        r"Holm correction over the seven prompt sets of a cohort). The test uses patient means and the CI all contours, so that the two can differ for small differences. (B) Gap to the English prompt of the same wording when both are run with the "
        r"fine-tuned model, which is what translation would still add after fine-tuning. TUM head and neck: held-out folds. HaN-Seg and TUM pelvis "
        r"(seven OARs, without the kidneys): Dice averaged over the five adapters, comparison added post hoc. "
        r"\textsuperscript{\dag}Language without any prompt in fine-tuning.}",
        r"\label{tab:translate}", r"\begin{tabular}{llll}", r"\toprule",
        r"Prompt set & TUM head and neck & HaN-Seg & TUM pelvis \\", r"\midrule",
        r"\multicolumn{4}{l}{\textbf{(A) Fine-tuned prompt against translation to English (zero-shot English prompt)}} \\"]
mid = [r"\addlinespace", r"\multicolumn{4}{l}{\textbf{(B) Gap to the English prompt after fine-tuning}} \\"]
(OUT / "supplement_translate_first.tex").write_text(
    "%% Generated by figure_scripts/make_translate_table.py. Do not edit.\n" + "\n".join(head + bodyA + mid + bodyB + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n", encoding="utf-8")
below = {co: sum(1 for s_ in SETS if by[(co, s_)]["p_holm"] < 0.05 and by[(co, s_)]["delta_dice"] < 0) for co in COHORT}
above = {co: sum(1 for s_ in SETS if by[(co, s_)]["p_holm"] < 0.05 and by[(co, s_)]["delta_dice"] > 0) for co in COHORT}
print("significantly below translation:", below, "| significantly above:", above)
for co in COHORT:
    print(f"\n{COHORT[co]} ({by[(co, 'DE_C2')]['n_oars']} OARs, {by[(co, 'DE_C2')]['n_patients']} patients, {by[(co, 'DE_C2')]['n_contours']} contours per set)")
    for s in SETS:
        r = by[(co, s)]
        print(f"  {s:6s} vs translation {r['delta_dice']:+.4f} [{r['delta_lo']:+.4f}, {r['delta_hi']:+.4f}]  p_holm {r['p_holm']:.2e}   gap to fine-tuned English {r['gap_ft']:+.4f} [{r['gap_ft_lo']:+.4f}, {r['gap_ft_hi']:+.4f}]")
