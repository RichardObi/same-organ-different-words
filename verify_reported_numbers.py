"""Recompute the numbers reported in the article and its supplement from the aggregate result tables in results/.

Prints one line per number (as printed in the paper, as recomputed, OK or MISMATCH) and a summary, and writes the same
to verification_report.txt. The script is the part of the authors' verification that needs aggregate tables only.
Numbers that can only be recomputed from per-contour results (patient-level values of confidential clinical data) were
verified by the authors with the same checks on the per-contour tables and are not covered here.

Usage: python3 verify_reported_numbers.py
"""

import csv, collections, json, sys
from pathlib import Path
import numpy as np

# All inputs are the aggregate tables of this repository (results without the scans that were in a cohort twice).
HERE = Path(__file__).resolve().parent
A = HERE / "results" / "primary"                      # fine-tuning pipeline: zero-shot and fine-tuned, three cohorts
P = HERE / "results" / "pelvic_benchmark"             # second inference pipeline (pelvis, ensembles)
OUT = HERE / "verification_report.txt"
lines, n_ok, n_bad = [], 0, 0


def L(f):
    return list(csv.DictReader(open(f)))


def keyed(rows, *k):
    return {tuple(r[x] for x in k) if len(k) > 1 else r[k[0]]: r for r in rows}


def f(x):
    return float(x)


def chk(where, label, shown, value, nd=3, scale=1.0, tol=None):
    """shown: the number as printed in the paper; value: recomputed; nd: decimals printed.
    where: location code in the authors' long-form manuscript (kept for traceability, not printed)."""
    global n_ok, n_bad
    v = value * scale
    tol = tol if tol is not None else 0.5 * 10 ** (-nd) + 1e-9
    ok = abs(round(v, nd) - shown) <= tol or abs(v - shown) <= tol
    n_ok += ok; n_bad += (not ok)
    lines.append(f"{'OK      ' if ok else 'MISMATCH'} {label}: paper {shown} | data {v:.{nd + 2}f}")


def section(t):
    lines.append(f"\n== {t}")

dT, dH, dP = (keyed(L(A / f"delta_by_set_{c}.csv"), "set") for c in ("tum", "hanseg", "tum_pelvis"))
gT, gH, gP = keyed(L(A / "primary_gap.csv"), "set"), keyed(L(A / "language_gap_hanseg.csv"), "set"), \
    keyed(L(A / "language_gap_tum_pelvis.csv"), "set")
poT = keyed(L(A / "per_oar_tum.csv"), "set", "structure")
scT, scH = keyed(L(A / "selfcheck.csv"), "set"), keyed(L(A / "selfcheck_hanseg.csv"), "set")
tc = keyed(L(A / "translate_comparator.csv"), "set")
ret = keyed(L(A / "retention.csv"), "cohort", "set")
tr = L(A / "training_summary.csv")


# ------------------------------------------------------------------ zero-shot, head and neck
section("Zero-shot accuracy and language effects, TUM head and neck and HaN-Seg")
chk("3.1", "EN name Dice", 0.682, f(dT["EN_C2"]["zs_dice"]))
chk("3.1", "EN name failed %", 18.0, f(dT["EN_C2"]["zs_fail_rate"]), 1, 100)
_sent = {l: f(dT[f"{l}_C3"]["zs_dice"]) - f(dT[f"{l}_C2"]["zs_dice"]) for l in ("EN", "DE", "ES", "FA")}
chk("3.1", "sentence minus name, smallest drop (EN)", -0.019, max(_sent[l] for l in ("EN", "DE", "ES")))
chk("3.1", "sentence minus name, largest drop (ES)", -0.034, min(_sent[l] for l in ("EN", "DE", "ES")))
chk("3.1", "sentence minus name, Farsi", 0.082, _sent["FA"])
chk("2.2", "prompts in total (14 + 9 OARs, nine prompt sets)", 207, (14 + 9) * 9, 0)
chk("3.1", "EN name empty %", 0.2, f(dT["EN_C2"]["zs_empty_rate"]), 1, 100)
for s, shown in (("EN_C2", 0.682), ("EN_C3", 0.663), ("DE_C2", 0.605), ("DE_C3", 0.574), ("ES_C2", 0.666),
                 ("ES_C3", 0.632), ("FA_C2", 0.398), ("FA_C3", 0.480), ("TG263", 0.544)):
    chk("Tab2", f"TUM {s} Dice", shown, f(dT[s]["zs_dice"]))
for s, shown in (("EN_C2", 18.0), ("EN_C3", 20.5), ("DE_C2", 29.4), ("DE_C3", 35.4), ("ES_C2", 20.2),
                 ("ES_C3", 26.0), ("FA_C2", 55.2), ("FA_C3", 44.3), ("TG263", 34.2)):
    chk("Tab2", f"TUM {s} failed %", shown, f(dT[s]["zs_fail_rate"]), 1, 100)
for s, shown in (("ES_C2", 0.2), ("DE_C2", 2.2), ("FA_C2", 22.4)):
    chk("3.1", f"TUM {s} empty %", shown, f(dT[s]["zs_empty_rate"]), 1, 100)
for s, shown in (("EN_C2", 0.733), ("EN_C3", 0.693), ("DE_C2", 0.597), ("DE_C3", 0.587), ("ES_C2", 0.709),
                 ("ES_C3", 0.655), ("FA_C2", 0.370), ("FA_C3", 0.423), ("TG263", 0.572)):
    chk("Tab2", f"HaN-Seg {s} Dice", shown, f(dH[s]["zs_dice"]))
for s, shown in (("DE_C2", 0.591), ("DE_C3", 0.562), ("ES_C2", 0.669), ("ES_C3", 0.643), ("FA_C2", 0.414),
                 ("FA_C3", 0.485), ("TG263", 0.567)):
    chk("S5", f"TUM {s} NSD 2 mm", shown, f(dT[s]["zs_nsd_2mm"]))
for st, shown in (("Bone_Mandible", 0.804), ("Brainstem", 0.829), ("Parotid_L", 0.805), ("Parotid_R", 0.817),
                  ("SpinalCord", 0.781), ("Cochlea_L", 0.353), ("Cochlea_R", 0.306), ("OpticChiasm", 0.281)):
    chk("3.1", f"TUM EN name {st}", shown, f(poT[("EN_C2", st)]["zs_dice"]))


section("Failure types")
chk("Tab3", "cochlea L EN-name change after adaptation", 0.19, f(poT[("EN_C2", "Cochlea_L")]["delta_dice"]), 2)
chk("Tab3", "cochlea R EN-name change after adaptation", 0.30, f(poT[("EN_C2", "Cochlea_R")]["delta_dice"]), 2)

section("Pelvis, zero-shot over nine organs at risk")
ov = keyed(L(P / "all_oars/prompts/overview.csv"), "code", "level")
for s, shown in (("EN_C2", 17.9), ("DE_C2", 24.1), ("FA_C2", 45.2)):
    chk("3.4", f"pelvis {s} empty %", shown, f(ov[tuple(s.split("_"))]["empty_pct_mean"]), 1)
ens = keyed(L(P / "all_oars/ensemble_and_failure_detection/ensemble_vs_en_c2.csv"), "combo")
best = max(ens.values(), key=lambda r: f(r["delta_mean"]))
chk("3.4", "best ensemble vs English name", -0.008, f(best["delta_mean"]))
lines.append(f"         best ensemble combination: {best['combo']}")
_e4 = [r for r in ens.values() if all(l in r["combo"] for l in ("EN", "DE", "ES", "FA"))]
chk("S", "four-language vote vs English name (one combination found)", 1, len(_e4), 0)
chk("S", "four-language vote vs English name", -0.012, f(_e4[0]["delta_mean"]))

section("Cross-lingual consistency check")
pol = keyed(L(P / "all_oars/ensemble_and_failure_detection/self_check_policy.csv"), "group", "tau")
lines.append("         (self_check_policy groups: " + ", ".join(sorted({k[0] for k in pol})) + ")")

section("LoRA fine-tuning, TUM head and neck")
chk("3.6", "EN name Dice after", 0.731, f(dT["EN_C2"]["ft_dice"]))
# surface Dice (3.1/3.6, Table S11) -- NSD at 2 mm is carried in delta_by_set
chk("3.6", "EN name NSD 2 mm zero-shot", 0.689, f(dT["EN_C2"]["zs_nsd_2mm"]))
chk("3.1", "FA name NSD 2 mm zero-shot", 0.414, f(dT["FA_C2"]["zs_nsd_2mm"]))
chk("3.6", "EN name change NSD 2 mm", 0.074, f(dT["EN_C2"]["delta_nsd_2mm"]))
chk("3.6", "EN name change NSD 2 mm CI lo", 0.067, f(dT["EN_C2"]["delta_nsd_2mm_lo"]))
chk("3.6", "EN name change NSD 2 mm CI hi", 0.080, f(dT["EN_C2"]["delta_nsd_2mm_hi"]))
for s, d, lo, hi in (("EN_C2", 0.049, 0.044, 0.054), ("EN_C3", 0.058, 0.053, 0.062), ("DE_C2", 0.127, 0.121, 0.133),
                     ("DE_C3", 0.138, 0.132, 0.144), ("ES_C2", 0.059, 0.055, 0.064), ("ES_C3", 0.083, 0.077, 0.088),
                     ("FA_C2", 0.185, 0.179, 0.191), ("FA_C3", 0.200, 0.193, 0.207), ("TG263", 0.087, 0.080, 0.094)):
    chk("Tab4", f"TUM {s} change", d, f(dT[s]["delta_dice"]))
    chk("Tab4", f"TUM {s} CI lo", lo, f(dT[s]["delta_dice_lo"])); chk("Tab4", f"TUM {s} CI hi", hi, f(dT[s]["delta_dice_hi"]))
for s, c in (("DE_C2", 101), ("DE_C3", 91), ("ES_C2", 65), ("ES_C3", 81), ("FA_C2", 48), ("FA_C3", 78), ("TG263", 28)):
    chk("Tab4", f"{s} gap closed %", c, f(gT[s]["gap_closed_pct"]), 0)
for s, d, lo, hi in (("DE_C2", 0.050, 0.045, 0.055), ("DE_C3", 0.050, 0.046, 0.054), ("ES_C2", 0.044, 0.039, 0.048),
                     ("ES_C3", 0.052, 0.047, 0.057), ("FA_C2", -0.099, -0.108, -0.090), ("FA_C3", 0.017, 0.012, 0.023),
                     ("TG263", -0.050, -0.055, -0.046)):
    chk("Tab4", f"{s} vs translate-first", d, f(tc[s]["delta_dice"]))
    chk("Tab4", f"{s} vs translate-first lo", lo, f(tc[s]["delta_lo"])); chk("Tab4", f"{s} vs translate-first hi", hi, f(tc[s]["delta_hi"]))
chk("3.6", "FA name below fine-tuned EN", 0.148, -f(gT["FA_C2"]["gap_ft"]))
chk("3.6", "... CI lo", 0.141, -f(gT["FA_C2"]["gap_ft_hi"]))
chk("3.6", "... CI hi", 0.155, -f(gT["FA_C2"]["gap_ft_lo"]))
chk("3.6", "DE name vs fine-tuned EN", 0.001, f(gT["DE_C2"]["gap_ft"]))
chk("3.6", "... CI lo", -0.001, f(gT["DE_C2"]["gap_ft_lo"]))
chk("3.6", "... CI hi", 0.003, f(gT["DE_C2"]["gap_ft_hi"]))
for st, d, a, b in (("Cochlea_L", 0.189, 78.3, 31.1), ("Cochlea_R", 0.298, 88.4, 21.1)):
    r = poT[("EN_C2", st)]
    chk("3.6", f"{st} change", d, f(r["delta_dice"]))
    chk("3.6", f"{st} failures before %", a, f(r["zs_fail_rate"]), 1, 100); chk("3.6", f"{st} failures after %", b, f(r["ft_fail_rate"]), 1, 100)
for s, z, ft in (("DE_C2", 0.918, 0.873), ("ES_C2", 0.929, 0.821), ("FA_C2", 0.861, 0.898)):
    chk("3.6", f"{s} self-check AUROC before", z, f(scT[s]["zs_auroc"])); chk("3.6", f"{s} AUROC after", ft, f(scT[s]["ft_auroc"]))
lc = L(A / "learning_curve.csv")
def lcm(k, s=None):
    rr = [r for r in lc if (r["n_train"] == str(k) or (k == 228 and r["n_train"] in ("", "228"))) and (s is None or r["set"] == s)]
    return rr
for k, shown in ((25, 0.055), (50, 0.056), (100, 0.046), (228, 0.019)):
    rr = lcm(k, "EN_C2")
    if rr: chk("3.6", f"learning curve EN gain, {k} patients", shown, f(rr[0]["delta_dice"]))
    else: lines.append(f"MISSING  learning curve row for {k} patients")
for k, shown in ((25, 0.110), (50, 0.120), (100, 0.104), (228, 0.088)):
    rr = lcm(k)
    if rr:
        w = np.array([f(r["n_contours"]) for r in rr]); d = np.array([f(r["delta_dice"]) for r in rr])
        chk("3.6", f"learning curve mean gain over sets, {k} patients", shown, float(np.mean(d)), tol=0.0015)
sd = L(A / "seeds.csv")
gains = sorted(f(r["delta_dice"]) for r in sd if r["set"] == "EN_C2" and r["seed"] in ("1", "2"))
chk("3.6", "seed gains (EN name), min", 0.058, gains[0])
chk("3.6", "seed gains, max", 0.059, gains[-1])
for sdd, shown in (("1", 0.107), ("2", 0.120)):     # mean gain over the nine prompt sets, 228 patients
    chk("3.6", f"mean gain over sets, seed {sdd}", shown, float(np.mean([f(r["delta_dice"]) for r in sd if r["seed"] == sdd])))
chk("S5", "GPU-hours of the 12 training runs", 18.8, sum(f(r["train_hours"]) for r in L(A / "training_summary.csv")), 1)
_tr = L(A / "training_summary.csv")
chk("2.6", "adapter parameters (million)", 3.49, f(_tr[0]["lora_params"]) / 1e6, 2)
chk("2.6", "adapter parameters as % of 440 million", 0.8, f(_tr[0]["lora_params"]) / 440e6, 1, 100)

section("Costs of fine-tuning outside the training domain")
for s, d, lo, hi in (("EN_C2", -0.034, -0.041, -0.026), ("EN_C3", -0.001, -0.008, 0.005), ("DE_C2", 0.097, 0.088, 0.106),
                     ("DE_C3", 0.096, 0.085, 0.107), ("ES_C2", -0.013, -0.020, -0.006), ("ES_C3", 0.034, 0.025, 0.045),
                     ("FA_C2", 0.152, 0.143, 0.160), ("FA_C3", 0.168, 0.157, 0.180), ("TG263", 0.049, 0.042, 0.056)):
    chk("Tab4", f"HaN-Seg {s} change", d, f(dH[s]["delta_dice"]))
    chk("Tab4", f"HaN-Seg {s} CI lo", lo, f(dH[s]["delta_dice_lo"])); chk("Tab4", f"HaN-Seg {s} CI hi", hi, f(dH[s]["delta_dice_hi"]))
for s, d, lo, hi in (("EN_C2", -0.004, -0.006, -0.002), ("EN_C3", -0.004, -0.006, -0.002), ("DE_C2", 0.011, 0.009, 0.013),
                     ("DE_C3", -0.066, -0.069, -0.063), ("ES_C2", -0.021, -0.022, -0.019), ("ES_C3", 0.007, 0.005, 0.009),
                     ("FA_C2", -0.024, -0.026, -0.022), ("FA_C3", -0.007, -0.008, -0.005), ("TG263", -0.010, -0.012, -0.008)):
    chk("Tab4", f"pelvis {s} change", d, f(dP[s]["delta_dice"]))
    chk("Tab4", f"pelvis {s} CI lo", lo, f(dP[s]["delta_dice_lo"])); chk("Tab4", f"pelvis {s} CI hi", hi, f(dP[s]["delta_dice_hi"]))
ni = {k: r["noninferior"] for k, r in ret.items()}
chk("3.7", "pelvic prompt sets non-inferior", 6, sum(v in ("True", "1", "true") for (c, s), v in ni.items() if c == "tum_pelvis"), 0)
chk("3.7", "HaN-Seg EN name not non-inferior", 1, float(ni[("hanseg", "EN_C2")] in ("False", "0", "false")), 0)
chk("3.7", "HaN-Seg ES name not non-inferior", 1, float(ni[("hanseg", "ES_C2")] in ("False", "0", "false")), 0)
poH = keyed(L(A / "per_oar_pooled_hanseg.csv"), "structure")
chk("3.7", "HaN-Seg per-OAR change, min (pituitary)", -0.053, f(poH["Pituitary"]["delta_dice"]))
chk("3.7", "HaN-Seg per-OAR change, max (oral cavity)", 0.163, f(poH["Cavity_Oral"]["delta_dice"]))
chk("3.7", "HaN-Seg DE name self-check before", 0.830, f(scH["DE_C2"]["zs_auroc"]))
chk("3.7", "HaN-Seg DE name self-check after", 0.59, f(scH["DE_C2"]["ft_auroc"]), 2)
ba = [f(r["delta_dice"]) for r in L(A / "by_adapter_tum_pelvis.csv")]
chk("3.7", "pelvic adapters, min", -0.026, min(ba))
chk("3.7", "pelvic adapters, max", -0.002, max(ba))
lines.append("         (by_group rows: " + "; ".join(f"{r['group']}|{r['sets']}|{f(r['delta_dice']):+.3f}" for r in L(A / "by_group_tum_pelvis.csv")) + ")")
nt = L(A / "negative_transfer_tum_pelvis.csv")
lines.append("         (negative_transfer rows: " + "; ".join(f"{r['row']}: excess {f(r['excess_delta']):+.3f} [{f(r['excess_lo']):+.3f}, {f(r['excess_hi']):+.3f}], ft empty {f(r['ft_empty_rate']):.3f}" for r in nt[:2]) + ")")
chk("3.7", "kidneys excess loss, exact training texts", -0.047, f(nt[0]["excess_delta"]))
chk("3.7", "kidneys excess loss, other wordings", -0.072, f(nt[1]["excess_delta"]))

section("Methods")
chk("2.8", "LR 5e-4 best inner-validation Dice", 0.318, f(next(r for r in tr if abs(f(r["lr"]) - 5e-4) < 1e-12)["val_dice_best"]))
chk("2.8", "LR 1e-3 best inner-validation Dice", 0.245, f(next(r for r in tr if abs(f(r["lr"]) - 1e-3) < 1e-12)["val_dice_best"]))
chk("2.8", "LR 1e-4 (fold 0, seed 0, all patients) best", 0.679,
    f(next(r for r in tr if abs(f(r["lr"]) - 1e-4) < 1e-12 and r["fold"] == "0" and r["seed"] == "0" and r["n_train"] in ("228", ""))["val_dice_best"]))
chk("2.8", "training runs", 12, len(tr), 0)
chk("2.8", "GPU hours", 18.8, sum(f(r["train_hours"]) for r in tr), 1)
chk("2.8", "trainable parameters (millions)", 3.49, f(tr[0]["lora_params"]) / 1e6, 2)


section("Additional results")
pp = keyed(L(A / "per_oar_pooled_tum_pelvis.csv"), "structure")
chk("3.7", "left femoral head pooled change", 0.037, f(pp["Femur_Head_L"]["delta_dice"]))
chk("3.7", "rectum pooled change", -0.069, f(pp["Rectum"]["delta_dice"]))
chk("3.7", "sigmoid pooled change", -0.045, f(pp["Colon_Sigmoid"]["delta_dice"]))
chk("3.7", "sigmoid failure rate after (%)", 99.6, f(pp["Colon_Sigmoid"]["ft_fail_rate"]), 1, 100)
chk("3.7", "sigmoid failure rate zero-shot (%)", 96.5, f(pp["Colon_Sigmoid"]["zs_fail_rate"]), 1, 100)
chk("3.7", "rectum failures zero-shot (%)", 29, f(pp["Rectum"]["zs_fail_rate"]), 0, 100)
chk("3.7", "rectum failures after (%)", 42, f(pp["Rectum"]["ft_fail_rate"]), 0, 100)
po = keyed(L(A / "per_oar_tum_pelvis.csv"), "set", "structure")
chk("3.3", "sigmoid colon, Spanish name: failures %", 78.0, f(po[("ES_C2", "Colon_Sigmoid")]["zs_fail_rate"]), 1, 100)
chk("3.4", "rectum, German sentence (contains Mastdarm)", 0.505, f(po[("DE_C3", "Rectum")]["zs_dice"]))
hs = keyed(L(A / "surface_by_set_hanseg.csv"), "set")
chk("Green S7", "HaN-Seg English name APL", 57.3, f(hs["EN_C2"]["zs_apl_1mm_cm"]), 1)
chk("Green S7", "HaN-Seg English sentence APL", 66.8, f(hs["EN_C3"]["zs_apl_1mm_cm"]), 1)
chk("highlights", "Farsi name loss, two decimals", 0.28, -f(gT["FA_C2"]["gap_zs"]), 2)
chk("highlights", "German name loss, two decimals", 0.08, -f(gT["DE_C2"]["gap_zs"]), 2)
chk("highlights", "Spanish name loss, two decimals", 0.02, -f(gT["ES_C2"]["gap_zs"]), 2)
_ph = keyed(L(A / "per_oar_hanseg.csv"), "set", "structure")
chk("3.3", "HaN-Seg left cochlea, English name", 0.69, f(_ph[("EN_C2", "Cochlea_L")]["zs_dice"]), 2)
chk("3.3", "HaN-Seg right cochlea, English name", 0.65, f(_ph[("EN_C2", "Cochlea_R")]["zs_dice"]), 2)
chk("S7", "right femoral head, German sentence", -0.335, f(po[("DE_C3", "Femur_Head_R")]["delta_dice"]))
chk("S7", "left femoral head, German sentence", 0.106, f(po[("DE_C3", "Femur_Head_L")]["delta_dice"]))
ph = {r["structure"]: f(r["delta_dice"]) for r in L(A / "per_oar_pooled_hanseg.csv")}
chk("S7", "HaN-Seg per-OAR change min (pituitary)", -0.053, ph["Pituitary"])
chk("S7", "HaN-Seg per-OAR change max (oral cavity)", 0.163, ph["Cavity_Oral"])
chk("S7", "HaN-Seg per-OAR min is pituitary", 1, float(min(ph, key=ph.get) == "Pituitary"), 0)
chk("S7", "HaN-Seg per-OAR max is oral cavity", 1, float(max(ph, key=ph.get) == "Cavity_Oral"), 0)
bg = [r for r in L(A / "by_group_tum_pelvis.csv") if r["sets"] == "all prompt sets"]
gd = {r["group"]: f(r["delta_dice"]) for r in bg}
chk("S7", "pelvic site change, max (rectal)", -0.004, gd["rectal"])
chk("S7", "pelvic site change, min", -0.017, min(gd.values()))
chk("3.7", "pelvic adapters min", -0.026, min(ba))
chk("3.7", "pelvic adapters max", -0.002, max(ba))
ntr = keyed(L(A / "negative_transfer_tum_pelvis.csv"), "row")
for row, d, lo, hi in (("exact training negative", 0.047, 0.032, 0.064), ("same organ, other wording or language", 0.072, 0.052, 0.093)):
    if row in ntr:
        r = ntr[row]
        chk("3.7", f"kidney excess loss ({row})", -d, f(r["excess_delta"])); chk("3.7", f"kidney excess CI ({row}) a", -hi, f(r["excess_lo"]))
        chk("3.7", f"kidney excess CI ({row}) b", -lo, f(r["excess_hi"]))

section("Surface Dice and added path length")
sb = {co: keyed(L(A / f"surface_by_set_{co}.csv"), "set") for co in ("tum", "hanseg", "tum_pelvis")}
sT, sH = sb["tum"], sb["hanseg"]
for t in ("1mm", "2mm", "3mm"):
    order = [f(sT[s][f"zs_nsd_{t}"]) for s in ("EN_C2", "ES_C2", "DE_C2", "FA_C2")]
    chk("3.1", f"names ranked EN > ES > DE > FA at {t}", 1, float(order == sorted(order, reverse=True)), 0)
chk("Disc", "EN name NSD 1 mm", 0.446, f(sT["EN_C2"]["zs_nsd_1mm"]))
chk("Disc", "EN name NSD 3 mm", 0.829, f(sT["EN_C2"]["zs_nsd_3mm"]))
chk("Disc", "FA name NSD 3 mm", 0.509, f(sT["FA_C2"]["zs_nsd_3mm"]))
for s, t, v in (("EN_C2", "1mm", 0.061), ("EN_C2", "3mm", 0.060), ("FA_C2", "1mm", 0.128), ("FA_C2", "3mm", 0.213)):
    chk("3.6/S8", f"TUM {s} change NSD {t}", v, f(sT[s][f"delta_nsd_{t}"]))
chk("3.7/S8", "HaN-Seg EN change NSD 1 mm", -0.044, f(sH["EN_C2"]["delta_nsd_1mm"]))
chk("3.7/S8", "HaN-Seg EN change NSD 3 mm", -0.018, f(sH["EN_C2"]["delta_nsd_3mm"]))
for k, v in (("delta_apl_1mm_cm", 10.7), ("delta_apl_1mm_cm_lo", 9.3), ("delta_apl_1mm_cm_hi", 12.0)):
    chk("3.7", f"HaN-Seg EN {k}", v, f(sH["EN_C2"][k]), 1)
for k, v in (("zs_apl_1mm_cm", 74.6), ("ft_apl_1mm_cm", 71.1), ("delta_apl_1mm_cm", -3.5), ("delta_apl_1mm_cm_lo", -4.1), ("delta_apl_1mm_cm_hi", -2.8)):
    chk("3.6", f"TUM EN {k}", v, f(sT["EN_C2"][k]), 1)


section("Further values, zero-shot and fine-tuned")
chk("3.3", "failed English names that failed under all nine prompt sets (%)", 61.5, 345 / 561, 1, 100)
for s, zs, ft in (("FA_C2", 0.954, 0.945), ("DE_C2", 0.830, 0.589), ("ES_C2", 0.579, 0.568)):
    chk("3.5", f"HaN-Seg {s} AUROC of the check, zero-shot", zs, f(scH[s]["zs_auroc"]))
    chk("3.5", f"HaN-Seg {s} AUROC of the check, adapted", ft, f(scH[s]["ft_auroc"]))
chk("3.5", "German name minus English name after adaptation", 0.001, f(dT["DE_C2"]["ft_dice"]) - f(dT["EN_C2"]["ft_dice"]))
chk("Disc", "TG-263 key Dice (TUM)", 0.544, f(dT["TG263"]["zs_dice"]))
chk("Disc", "German name Dice (TUM)", 0.605, f(dT["DE_C2"]["zs_dice"]))


section("Sentence against name")

_cl = [f(gT[s]["gap_closed_pct"]) for s in gT]
chk("Fig1", "gap closed, smallest (%)", 28, min(_cl), 0)
chk("Fig1", "gap closed, largest (%)", 101, max(_cl), 0)


section("Consistency check outside head and neck, forgetting on HaN-Seg, boundary metrics, metric agreement")
_poH = keyed(L(A / "per_oar_hanseg.csv"), "set", "structure")
_enH = [r for (st, _), r in _poH.items() if st == "EN_C2"]
chk("S9", "HaN-Seg English name: OARs with a loss", 13, sum(f(r["delta_dice"]) < 0 for r in _enH), 0)
chk("S9", "HaN-Seg English name: OARs with a loss and CI below zero", 11, sum(f(r["delta_hi"]) < 0 for r in _enH), 0)
for _st, _v in (("Cochlea_L", -0.124), ("Pituitary", -0.085), ("Bone_Mandible", -0.061), ("OpticNrv_R", -0.061)):
    chk("S9", f"HaN-Seg English name change, {_st}", _v, f(_poH[("EN_C2", _st)]["delta_dice"]))
_sT = keyed(L(A / "surface_by_set_tum.csv"), "set")
chk("S10", "Farsi name surface Dice 1 mm", 0.273, f(_sT["FA_C2"]["zs_nsd_1mm"]))
chk("S10", "Farsi name surface Dice 3 mm", 0.509, f(_sT["FA_C2"]["zs_nsd_3mm"]))
chk("S10", "English name: surface beyond 3 mm (%)", 17, 1 - f(_sT["EN_C2"]["zs_nsd_3mm"]), 0, 100)
chk("S10", "Farsi name: surface beyond 3 mm (%), 'about half'", 49, 1 - f(_sT["FA_C2"]["zs_nsd_3mm"]), 0, 100)
chk("S10", "relative APL English name, TUM", 0.63, f(_sT["EN_C2"]["zs_rel_apl_1mm"]), 2)
chk("S10", "relative APL Farsi name, TUM", 0.79, f(_sT["FA_C2"]["zs_rel_apl_1mm"]), 2)
_sum = {(r["cohort"], r["set"]): r for r in L(HERE / "results" / "figure_data" / "figure_data_S_change_per_oar_summary.csv")}
for _co, _m_, _sd in (("tum", 0.11, 0.15), ("hanseg", 0.06, 0.16), ("tum_pelvis", -0.01, 0.06)):
    chk("FigS4", f"{_co}: mean change over all cells", _m_, f(_sum[(_co, "all")]["mean_change"]), 2); chk("FigS4", f"{_co}: SD over all cells", _sd, f(_sum[(_co, "all")]["sd_change"]), 2)

section("Share of the three most affected organs, prior from the prompt set itself")
chk("3.5", "fold 0, English name, 228 patients, seed 0 (unrounded 0.0195 would print 0.019)", 0.019, f(next(r for r in L(A / "learning_curve.csv") if r["set"] == "EN_C2" and r["n_train"] == "228")["delta_dice"]))

# ------------------------------------------------------------------ sensitivity analysis with clinician-preferred terms (23 December 2026)
section("Sensitivity analysis with clinician-preferred terms (post hoc)")
_SE = HERE / "results" / "sensitivity"
_SR = _SE
_sr = {(r["id"], r["cohort"], r["model"]): r for r in csv.DictReader(open(_SR / "sensitivity_results.csv", encoding="utf-8"))}
_ss = {(r["variant"], r["cohort"], r["set"], r["model"], r["scope"]): r for r in csv.DictReader(open(_SR / "sensitivity_sets.csv", encoding="utf-8"))}
_rp = list(csv.DictReader(open(_SR / "sensitivity_reproduction.csv", encoding="utf-8")))
_mn = list(csv.DictReader(open(_SE / "manifest.csv", encoding="utf-8")))
chk("S11", "alternatives in total", 47, len(_mn), 0)
chk("S11", "core alternatives", 33, sum(r["variant"] == "preferred" for r in _mn), 0)
chk("S11", "core alternatives, head and neck", 17, sum(r["variant"] == "preferred" and r["region"] == "hn" for r in _mn), 0)
chk("S11", "core alternatives, pelvis", 16, sum(r["variant"] == "preferred" and r["region"] == "pelvis" for r in _mn), 0)
chk("S11", "Latin forms", 14, sum(r["variant"] == "latin" for r in _mn), 0)
chk("S11", "rows marked as low priority", 4, sum(r["low_priority"] == "1" for r in _mn), 0)
chk("S11", "result lines", 156, len(_sr), 0)
chk("S11", "reproduction lines", 32, len(_rp), 0)
chk("S11", "reproduction: largest Dice difference", 0.010, max(f(r["max_abs_diff"]) for r in _rp))
chk("S11", "reproduction: smallest share within 0.001 (%)", 97.6, min(f(r["share_within_0_001"]) for r in _rp), 1, 100)
_core = [r for r in _sr.values() if r["variant"] == "preferred" and r["model"] == "zs" and r["cohort"] in ("tum", "tum_pelvis")]
_d = lambda r: f(r["delta_dice"])
chk("S11", "core zero-shot rows", 33, len(_core), 0)
chk("S11", "smallest change", -0.097, min(map(_d, _core)))
chk("S11", "largest change", 0.732, max(map(_d, _core)))
chk("S11", "CI excludes zero", 24, sum(r["ci_excludes_zero"] == "1" for r in _core), 0)
chk("S11", "... gains", 15, sum(r["ci_excludes_zero"] == "1" and _d(r) > 0 for r in _core), 0)
chk("S11", "... losses", 9, sum(r["ci_excludes_zero"] == "1" and _d(r) < 0 for r in _core), 0)
chk("S11", "Holm-adjusted p below 0.05", 22, sum(f(r["p_holm"]) < 0.05 for r in _core), 0)
chk("S11", "gains beyond the margin", 11, sum(f(r["delta_lo"]) > 0.02 for r in _core), 0)
chk("S11", "losses beyond the margin", 4, sum(f(r["delta_hi"]) < -0.02 for r in _core), 0)
chk("S11", "within the margin", 16, sum(r["within_margin"] == "1" for r in _core), 0)
_r = _sr[("ALT01", "tum_pelvis", "zs")]
for _lab, _k, _v, _nd in (("Mastdarm", "dice_original", 0.000, 3), ("Rektum", "dice_alternative", 0.732, 3), ("change", "delta_dice", 0.732, 3), ("CI lo", "delta_lo", 0.721, 3), ("CI hi", "delta_hi", 0.742, 3),
                          ("English name", "dice_english", 0.738, 3), ("failed before (%)", "fail_pct_original", 100.0, 1), ("failed after (%)", "fail_pct_alternative", 1.4, 1),
                          ("empty before (%)", "empty_pct_original", 33.0, 1), ("empty after (%)", "empty_pct_alternative", 0.0, 1)):
    chk("S11", f"rectum, German name: {_lab}", _v, f(_r[_k]), _nd)
_r = _sr[("ALT02", "tum_pelvis", "zs")]
for _lab, _k, _v in (("as run", "dice_original", 0.505), ("Rektum", "dice_alternative", 0.664), ("change", "delta_dice", 0.159), ("CI lo", "delta_lo", 0.141), ("CI hi", "delta_hi", 0.177), ("English sentence", "dice_english", 0.632)):
    chk("S11", f"rectum, German sentence: {_lab}", _v, f(_r[_k]))
for _i, _v in (("ALT58", 0.134), ("ALT59", 0.064), ("ALT62", 0.151), ("ALT70", 0.106), ("ALT57", 0.018), ("ALT65", 0.038), ("ALT71", 0.079), ("ALT72", 0.050), ("ALT63", 0.029),
               ("ALT64", -0.080), ("ALT60", 0.007), ("ALT61", 0.034), ("ALT68", -0.029), ("ALT69", -0.033)):
    chk("S11", f"{_i} TUM head and neck, zero-shot change", _v, _d(_sr[(_i, "tum", "zs")]))
chk("S11", "Parotis, left: reaches the English name within 0.005", 1, float(abs(f(_sr[("ALT58", "tum", "zs")]["dice_alternative"]) - f(_sr[("ALT58", "tum", "zs")]["dice_english"])) < 0.005), 0)
chk("S11", "Spanish alternatives: largest absolute change", 0.018, max(abs(_d(r)) for r in _core if r["set"].startswith("ES")))
chk("S11", "Sigma: Dice as run", 0.097, f(_sr[("ALT03", "tum_pelvis", "zs")]["dice_original"]))
chk("S11", "Sigma: Dice", 0.000, f(_sr[("ALT03", "tum_pelvis", "zs")]["dice_alternative"]))
chk("S11", "Sigma: empty masks (%)", 100.0, f(_sr[("ALT03", "tum_pelvis", "zs")]["empty_pct_alternative"]), 1)
chk("S11", "Darm (bowel bag): Dice", 0.033, f(_sr[("ALT73", "tum_pelvis", "zs")]["dice_alternative"]))
for _i in ("ALT16", "ALT17", "ALT18", "ALT19"):
    chk("S11", f"{_i} Farsi femoral head, alternative: empty masks (%)", 100.0, f(_sr[(_i, "tum_pelvis", "zs")]["empty_pct_alternative"]), 1)
for _k, _g0, _g1, _lo, _hi in ((("preferred", "tum_pelvis", "DE_C2", "zs", "all"), -0.102, -0.008, -0.011, -0.005), (("preferred", "tum", "DE_C2", "zs", "all"), -0.077, -0.056, -0.059, -0.052),
                               (("preferred", "tum", "DE_C3", "zs", "all"), -0.089, -0.077, -0.082, -0.073), (("latin", "tum", "DE_C2", "zs", "all"), -0.077, -0.019, -0.022, -0.017)):
    _r = _ss[_k]
    chk("S11/Tab1", f"{_k[0]} {_k[1]} {_k[2]}: gap as run", _g0, f(_r["gap_as_run"])); chk("S11/Tab1", f"... gap with the alternatives", _g1, f(_r["gap_alternative"]))
    chk("S11", "... CI lo", _lo, f(_r["gap_alt_lo"])); chk("S11", "... CI hi", _hi, f(_r["gap_alt_hi"]))
chk("S11", "German pelvic name gap closed (%)", 92, f(_ss[("preferred", "tum_pelvis", "DE_C2", "zs", "all")]["gap_closed_pct"]), 0)
for _k, _g0, _g1 in ((("preferred", "tum_pelvis", "DE_C3", "zs", "all"), 0.009, 0.032), (("preferred", "hanseg", "DE_C2", "zs", "all"), -0.136, -0.084), (("preferred", "hanseg", "DE_C3", "zs", "all"), -0.106, -0.069),
                     (("preferred", "tum_pelvis", "FA_C2", "zs", "all"), -0.189, -0.189), (("preferred", "tum_pelvis", "FA_C3", "zs", "all"), -0.187, -0.187),
                     (("preferred", "tum_pelvis", "ES_C2", "zs", "all"), 0.028, 0.028), (("preferred", "tum_pelvis", "ES_C3", "zs", "all"), -0.011, -0.017), (("preferred", "tum", "ES_C3", "zs", "all"), -0.031, -0.031)):
    chk("S11/Tab1", f"{_k[1]} {_k[2]}: gap as run", _g0, f(_ss[_k]["gap_as_run"])); chk("S11/Tab1", "... gap with the preferred terms", _g1, f(_ss[_k]["gap_alternative"]))
_r = _ss[("preferred", "tum", "DE_C2", "ft", "all")]
chk("S11", "fine-tuned, German names with preferred terms: Dice", 0.731, f(_r["dice_alternative"]))
chk("S11", "... as run", 0.732, f(_r["dice_as_run"]))
chk("S11", "... change", -0.001, f(_r["delta_dice"]))
chk("S11", "... CI lo", -0.003, f(_r["delta_lo"]))
chk("S11", "... CI hi", 0.000, f(_r["delta_hi"]))
_ft = [r for r in _sr.values() if r["variant"] == "preferred" and r["model"] == "ft" and r["cohort"] in ("tum", "tum_pelvis")]
chk("S11", "fine-tuned: alternatives within the margin", 27, sum(r["within_margin"] == "1" for r in _ft), 0)
chk("S11", "fine-tuned: Rektum", 0.682, f(_sr[("ALT01", "tum_pelvis", "ft")]["dice_alternative"]))
chk("S11", "fine-tuned: English name, rectum", 0.696, f(_sr[("ALT01", "tum_pelvis", "ft")]["dice_english"]))
chk("S11", "fine-tuned: Mastdarm", 0.000, f(_sr[("ALT01", "tum_pelvis", "ft")]["dice_original"]))
_hs = [r for r in _sr.values() if r["variant"] == "preferred" and r["model"] == "zs" and r["cohort"] == "hanseg"]
chk("S11", "HaN-Seg: alternatives", 17, len(_hs), 0)
chk("S11", "HaN-Seg: CI excludes zero", 13, sum(r["ci_excludes_zero"] == "1" for r in _hs), 0)
chk("S11", "... gains", 11, sum(r["ci_excludes_zero"] == "1" and _d(r) > 0 for r in _hs), 0)
chk("S11", "... losses", 2, sum(r["ci_excludes_zero"] == "1" and _d(r) < 0 for r in _hs), 0)
chk("S11", "HaN-Seg: Chiasma", 0.368, _d(_sr[("ALT62", "hanseg", "zs")]))
chk("S11", "HaN-Seg: Parotis, left", 0.242, _d(_sr[("ALT58", "hanseg", "zs")]))
_r = _ss[("latin", "tum", "DE_C2", "zs", "all")]
chk("S11", "Latin forms: German names as run", 0.605, f(_r["dice_as_run"]))
chk("S11", "... with Latin forms", 0.663, f(_r["dice_alternative"]))
_la = [r for r in _sr.values() if r["variant"] == "latin" and r["model"] == "zs" and r["cohort"] == "tum"]
chk("S11", "Latin forms: gains with a CI above zero", 11, sum(r["ci_excludes_zero"] == "1" and _d(r) > 0 for r in _la), 0)
chk("S11", "Nervus opticus, right", 0.338, _d(_sr[("ALT43", "tum", "zs")]))
chk("S11", "Mandibula, sentence", 0.158, _d(_sr[("ALT49", "tum", "zs")]))
chk("S11", "Cavum oris: as run", 0.466, f(_sr[("ALT37", "tum", "zs")]["dice_original"]))
chk("S11", "Cavum oris", 0.043, f(_sr[("ALT37", "tum", "zs")]["dice_alternative"]))


# ------------------------------------------------------------------ fine-tuning against translation to English, all cohorts
section("LoRA fine-tuning against translation to English in the three cohorts (post hoc outside TUM head and neck)")
_tf = {(r["cohort"], r["set"]): r for r in L(HERE / "results" / "figure_data" / "figure_data_S_translate_first.csv")}
_ne = ["DE_C2", "DE_C3", "ES_C2", "ES_C3", "FA_C2", "FA_C3", "TG263"]
_tc0 = keyed(L(A / "translate_comparator.csv"), "set")
_g0 = {"tum": keyed(L(A / "primary_gap.csv"), "set"), "hanseg": keyed(L(A / "language_gap_hanseg.csv"), "set"), "tum_pelvis": keyed(L(A / "language_gap_tum_pelvis.csv"), "set")}
for s_, d_ in (("DE_C2", 0.050), ("DE_C3", 0.050), ("ES_C2", 0.044), ("ES_C3", 0.052), ("FA_C2", -0.099), ("FA_C3", 0.017), ("TG263", -0.050)):
    chk("S-tr", f"TUM {s_} fine-tuned minus translation", d_, f(_tf[("tum", s_)]["delta_dice"]))
    chk("S-tr", f"TUM {s_} equals translate_comparator.csv", round(f(_tc0[s_]["delta_dice"]), 6), f(_tf[("tum", s_)]["delta_dice"]), 6)
_ds = [f(_tf[("tum", s_)]["delta_dice"]) for s_ in ("DE_C2", "DE_C3", "ES_C2", "ES_C3")]
chk("Abstract", "German and Spanish prompts above translation in the training cohort, smallest", 0.044, min(_ds))
chk("Abstract", "... largest", 0.052, max(_ds))
for co_, nb_, lo_, hi_ in (("hanseg", 6, 0.010, 0.211), ("tum_pelvis", 5, 0.057, 0.218)):
    _sig = [-f(_tf[(co_, s_)]["delta_dice"]) for s_ in _ne if f(_tf[(co_, s_)]["p_holm"]) < 0.05 and f(_tf[(co_, s_)]["delta_dice"]) < 0]
    chk("S-tr", f"{co_}: prompt sets significantly below translation (Holm p < 0.05)", nb_, len(_sig), 0)
    chk("S-tr", f"{co_}: smallest significant loss against translation", lo_, min(_sig)); chk("S-tr", f"{co_}: largest", hi_, max(_sig))
chk("S-tr", "HaN-Seg: prompt sets with a mean below translation", 7, sum(f(_tf[("hanseg", s_)]["delta_dice"]) < 0 for s_ in _ne), 0)
chk("S-tr", "TUM pelvis: Spanish name above translation", 0.008, f(_tf[("tum_pelvis", "ES_C2")]["delta_dice"]))
chk("3.5", "prompt sets significantly below translation outside the training cohort (of 14)", 11,
    sum(f(_tf[(co_, s_)]["p_holm"]) < 0.05 and f(_tf[(co_, s_)]["delta_dice"]) < 0 for co_ in ("hanseg", "tum_pelvis") for s_ in _ne), 0)
chk("S-tr", "TUM: fine-tuned prompt sets above the fine-tuned English prompt with a CI above zero", 0, sum(f(_tf[("tum", s_)]["gap_ft_lo"]) > 0 for s_ in _ne), 0)
for co_, g_ in _g0.items():
    for s_ in _ne:
        chk("S-tr", f"{co_} {s_} gap to English after fine-tuning equals the gap table", round(f(g_[s_]["gap_ft"]), 6), f(_tf[(co_, s_)]["gap_ft"]), 6)

# ------------------------------------------------------------------ language gap closed in all three cohorts (Table 1B)
section("Language gap closed by fine-tuning in HaN-Seg and TUM pelvis")
for co_, exp_ in (("hanseg", {"DE_C2": 96, "DE_C3": 91, "ES_C2": 87, "ES_C3": 95, "FA_C2": 51, "FA_C3": 63, "TG263": 52}),
                  ("tum_pelvis", {"DE_C2": 15, "ES_C3": 98, "FA_C2": -10, "FA_C3": -2, "TG263": -10})):
    for s_, v_ in exp_.items():
        chk("Tab1B", f"{co_} {s_} language gap closed %", v_, f(_g0[co_][s_]["gap_closed_pct"]), 0)
for s_ in ("DE_C3", "ES_C2"):
    chk("Tab1B", f"tum_pelvis {s_}: zero-shot gap not negative, so no gap to close (1 = true)", 1, float(f(_g0["tum_pelvis"][s_]["gap_zs"]) >= 0), 0)
chk("S9", "pelvis German sentence: gap to English after fine-tuning", 0.054, -f(_g0["tum_pelvis"]["DE_C3"]["gap_ft"]))
chk("S9", "pelvis Spanish name: advantage zero-shot", 0.029, f(_g0["tum_pelvis"]["ES_C2"]["gap_zs"]))
chk("S9", "... after fine-tuning", 0.012, f(_g0["tum_pelvis"]["ES_C2"]["gap_ft"]))
chk("S9", "pelvis Spanish sentence: zero-shot gap", 0.011, -f(_g0["tum_pelvis"]["ES_C3"]["gap_zs"]))
chk("3.5", "HaN-Seg: smallest share of the gap closed", 51, min(f(r["gap_closed_pct"]) for r in _g0["hanseg"].values()), 0)
chk("3.5", "HaN-Seg: largest share of the gap closed", 96, max(f(r["gap_closed_pct"]) for r in _g0["hanseg"].values()), 0)
chk("3.5", "pelvis: prompt sets whose gap widened", 3, sum(f(r["gap_closed_pct"]) < 0 for r in _g0["tum_pelvis"].values() if r["gap_closed_pct"] not in ("", "nan")), 0)
chk("Tab1B", "largest Holm-adjusted p of the change of the gap over the three cohorts (below 0.001)", 0.0, max(f(r["p_holm"]) for g_ in _g0.values() for r in g_.values()), 3)


text = "\n".join(lines) + f"\n\nSUMMARY: {n_ok} numbers reproduced, {n_bad} mismatches\n"
OUT.write_text(text)
print(text)
