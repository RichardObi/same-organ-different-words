"""The analysis on a fake results folder with realistic numbers and known effects."""

import json

import numpy as np

import ft_analysis as FA
import ft_common as FC
import ft_config as C

SETS = ["EN_C2", "EN_C3", "DE_C2", "DE_C3", "ES_C2", "ES_C3", "FA_C2", "FA_C3", "TG263"]
# zero-shot penalty per set and what fine-tuning on EN+DE names does to it
ZS_PEN = dict(EN_C2=0, EN_C3=-0.02, DE_C2=-0.08, DE_C3=-0.11, ES_C2=-0.015, ES_C3=-0.05, FA_C2=-0.28,
              FA_C3=-0.20, TG263=-0.10)
FT_GAIN = dict(EN_C2=0.03, EN_C3=0.02, DE_C2=0.10, DE_C3=0.06, ES_C2=0.02, ES_C3=0.02, FA_C2=0.02,
               FA_C3=0.01, TG263=0.05)


def make_fake_root(root, n_cases=60, seed=0):
    rng = np.random.default_rng(seed)
    cases = [f"case_{100 + i}" for i in range(n_cases)]
    folds = [cases[i::5] for i in range(5)]
    ft_rows = {k: [] for k in range(5)}
    zs_all = []
    for k in range(5):
        for case in folds[k]:
            for st in C.OARS_HN:
                base = rng.uniform(0.45, 0.9) if "Cochlea" not in st else rng.uniform(0.0, 0.6)
                for s in SETS:
                    z = float(np.clip(base + ZS_PEN[s] + rng.normal(0, 0.05), 0, 1))
                    f = float(np.clip(z + FT_GAIN[s] + rng.normal(0, 0.03), 0, 1))
                    agree_z = "" if s.startswith("EN") else round(float(np.clip(1 - abs(z - base) * 2, 0, 1)), 4)
                    agree_f = "" if s.startswith("EN") else round(float(np.clip(1 - abs(f - base) * 2, 0, 1)), 4)
                    lang, level = (s.split("_") if s != "TG263" else ("TG263", "name"))
                    common = dict(case=case, structure=st, set=s, language=lang, level=level, nsd_2mm=z,
                                  pred_empty=int(z == 0))
                    zs_all.append(dict(common, model="zs", run="zeroshot", dice=z, agree_ref_dice=agree_z))
                    ft_rows[k].append(dict(common, model="ft", run=f"fold{k}_seed0_lr0.0005", dice=f,
                                           nsd_2mm=f, agree_ref_dice=agree_f, pred_empty=int(f == 0)))
    (root / "zeroshot" / "tum").mkdir(parents=True)
    FC.write_rows(root / "zeroshot" / "tum" / "results.csv", zs_all)
    for k in range(5):
        d = root / "runs" / f"fold{k}_seed0_lr0.0005"
        (d / "eval" / "tum").mkdir(parents=True)
        FC.write_rows(d / "eval" / "tum" / "results.csv", ft_rows[k])
        FC.write_json(d / "config.json", dict(run=d.name, fold=k, seed=0, lr=5e-4, n_train=0, tag="",
                                              split=dict(train=[c for c in cases if c not in folds[k]][:-5],
                                                         val=[], test=folds[k]),
                                              params=dict(lora_params=3_000_000)))
        log = [dict(iter=0, kind="val", lr=0, val_dice=0.70)]
        for it in range(500, 10001, 500):
            log.append(dict(iter=it, kind="train", lr=1e-4, train_loss=0.6 - it / 1e5))
            log.append(dict(iter=it, kind="val", lr=1e-4, val_dice=0.70 + 0.05 * (1 - np.exp(-it / 2000))))
        FC.write_rows(d / "train_log.csv", log)
    FC.write_json(root / "lr_choice.json", dict(lr=5e-4))
    return cases


def test_run_all_recovers_known_effects(tmp_path):
    make_fake_root(tmp_path)
    t = FA.run_all(tmp_path, n_boot=400, figures=True)
    prim = {r["set"]: r for r in t["primary"]}
    # delta_gap = FT_GAIN[set] - FT_GAIN[reference]
    for s, r in prim.items():
        ref = r["reference"]
        expect = FT_GAIN[s] - FT_GAIN[ref]
        assert abs(r["delta_gap"] - expect) < 0.015, (s, r["delta_gap"], expect)
        assert r["delta_gap_lo"] <= r["delta_gap"] <= r["delta_gap_hi"]
        assert r["n_patients"] == 60
    assert prim["DE_C2"]["p_holm"] < 0.001 and prim["DE_C2"]["delta_gap"] > 0.05
    grid = {(r["language"], r["wording"]): r for r in t["grid"]}
    assert set(grid) == {("seen", "seen"), ("seen", "unseen"), ("unseen", "seen"), ("unseen", "unseen")}
    assert grid[("seen", "seen")]["sets"] == "EN_C2+DE_C2"
    assert grid[("unseen", "seen")]["sets"] == "ES_C2+FA_C2"            # names, in a new language
    assert grid[("seen", "unseen")]["sets"] == "EN_C3+DE_C3+TG263"
    tr = {r["set"]: r for r in t["translate"]}
    assert abs(tr["FA_C2"]["delta_dice"] - (ZS_PEN["FA_C2"] + FT_GAIN["FA_C2"])) < 0.02
    sc = {r["set"]: r for r in t["selfcheck"]}
    assert all(0 <= r["zs_auroc"] <= 1 for r in sc.values())
    out = tmp_path / "analysis"
    for f in ("fig1_language_gap.png", "fig2_delta_by_set.png", "fig3_per_oar_heatmap_tum.png",
              "fig4_paired_scatter_tum.png", "fig5_training_curves.png", "fig6_selfcheck.png",
              "figure_captions.md"):
        assert (out / f).exists(), f
    tsum = FC.read_rows(out / "training_summary.csv")
    assert len(tsum) == 5 and all(float(r["best_iter"]) == 10000 for r in tsum)
    json.dumps([dict(r) for r in t["primary"]], default=float)      # serialisable


def test_compare_benchmark(tmp_path):
    make_fake_root(tmp_path, n_cases=10)
    zs = FC.read_rows(tmp_path / "zeroshot" / "tum" / "results.csv")
    bench = tmp_path / "bench"
    for code in ("EN", "DE", "ES", "FA"):
        rows = [dict(case=r["case"], structure=r["structure"], level=r["level"],
                     dice=float(r["dice"]) + (0.01 if (code == "FA" and r["structure"] == "Pituitary") else 0))
                for r in zs if r["language"] == code]
        (bench / f"exp_n2_{code.lower()}").mkdir(parents=True)
        FC.write_rows(bench / f"exp_n2_{code.lower()}" / "results.csv", rows)
    rows = FA.compare_benchmark(tmp_path, "tum", bench, tmp_path / "analysis")
    assert len(rows) == 10 * 14 * 8                       # TG263 has no benchmark counterpart
    assert abs(rows[0]["abs_diff"] - 0.01) < 1e-6 and rows[0]["structure"] == "Pituitary"
    assert sum(r["abs_diff"] > 1e-6 for r in rows) == 10 * 2


def test_pelvis_scope_and_training_negatives(tmp_path):
    """External pelvic cohort: OARs prompted with a training negative (kidneys) are analysed apart (not in the
    retention table) and in negative_transfer: the exact trained texts (EN/DE names) vs the same organ in other
    words; the patient scope is left out; the TG-263 set uses the TG-263 name of the bowel bag."""
    import ft_prompts as FP
    make_fake_root(tmp_path)
    rng = np.random.default_rng(1)
    prompts = {"Bladder": {"EN_C2": "urinary bladder", "DE_C2": "Harnblase", "ES_C2": "vejiga urinaria",
                           "EN_C3": "Segment the urinary bladder."},
               "Kidney_L": {"EN_C2": "left kidney", "DE_C2": "linke Niere", "ES_C2": "riñón izquierdo",
                            "EN_C3": "Segment the left kidney, the organ that filters the blood."},
               "PenileBulb": {"EN_C2": "penile bulb", "DE_C2": "Bulbus penis", "ES_C2": "bulbo del pene",
                              "EN_C3": "Segment the penile bulb."}}
    zs, ft = [], {k: [] for k in range(5)}
    for i in range(20):
        case = f"case_{1001 + i}"
        for st, sets in prompts.items():
            for s, text in sets.items():
                z = float(rng.uniform(0.6, 0.9))
                lang, level = s.split("_")
                common = dict(case=case, structure=st, set=s, language=lang, level=level, prompt=text)
                zs.append(dict(common, model="zs", dice=z, nsd_2mm=z, pred_empty=0))
                for k in range(5):
                    # kidneys: the trained texts come out empty, other wordings lose half their Dice
                    f = (0.0 if s in ("EN_C2", "DE_C2") else z / 2) if st == "Kidney_L" else z - 0.01
                    ft[k].append(dict(common, model="ft", run=f"fold{k}_seed0_lr0.0005", dice=f, nsd_2mm=f,
                                      pred_empty=int(f == 0)))
    (tmp_path / "zeroshot" / "tum_pelvis").mkdir(parents=True)
    FC.write_rows(tmp_path / "zeroshot" / "tum_pelvis" / "results.csv", zs)
    for k in range(5):
        d = tmp_path / "runs" / f"fold{k}_seed0_lr0.0005" / "eval" / "tum_pelvis"
        d.mkdir(parents=True)
        FC.write_rows(d / "results.csv", ft[k])
    excl = {("case_1001", "PenileBulb"), ("case_1002", "PenileBulb")}
    groups = {"tum_pelvis": {f"case_{1001 + i}": ("prostate primary" if i < 10 else "cervix") for i in range(20)}}
    t = FA.run_all(tmp_path, n_boot=200, figures=True, exclude_pairs={"tum_pelvis": excl}, groups=groups)
    pel, neg = t["contours"]["tum_pelvis"], t["contours"]["tum_pelvis_negatives"]
    assert {r["structure"] for r in pel} == {"Bladder", "PenileBulb"}
    assert {r["structure"] for r in neg} == {"Kidney_L"}
    assert not any((r["case"], r["structure"]) in excl for r in pel)
    assert len([r for r in pel if r["structure"] == "PenileBulb"]) == 18 * 4
    cohorts = {r["cohort"] for r in t["retention"]}
    assert "tum_pelvis" in cohorts and "tum_pelvis_negatives" not in cohorts
    nt = {r["row"]: r for r in t["negative_transfer"]["tum_pelvis"]}
    ex, other = nt["exact training negative"], nt["same organ, other wording or language"]
    assert ex["trained_negative"] and ex["sets"] == "EN_C2,DE_C2" and ex["ft_empty_rate"] == 1.0
    assert ex["ft_dice"] == 0.0 and ex["zs_empty_rate"] == 0.0
    assert not other["trained_negative"] and 0.3 < other["ft_dice"] < 0.46 and other["ft_empty_rate"] == 0.0
    # excess: kidney change minus the change of bladder / penile bulb (-0.01) in the same patients
    assert abs(ex["excess_delta"] - (-ex["zs_dice"] + 0.01)) < 0.02 and ex["excess_hi"] < 0
    assert nt["ES_C2"]["p_excess_holm"] < 0.05 and not nt["ES_C2"]["trained_negative"]
    assert (tmp_path / "analysis" / "fig9_negative_transfer_tum_pelvis.png").exists()
    assert (tmp_path / "analysis" / "negative_transfer_tum_pelvis.csv").exists()
    assert FP.prompt_set("TG263", ["BowelBag", "Bladder"])["prompts"] == {"BowelBag": "Bag_Bowel", "Bladder": "Bladder"}
    # the external-cohort picture and the written report
    e = t["external"]["tum_pelvis"]
    assert abs(e["pooled"]["delta_dice"] + 0.01) < 1e-6 and e["pooled"]["delta_hi"] < 0
    assert {r["group"] for r in e["by_group"]} == {"prostate primary", "cervix"}
    assert len(e["by_adapter"]) == 5 and all(abs(r["delta_dice"] + 0.01) < 1e-6 for r in e["by_adapter"])
    assert {r["structure"] for r in e["per_oar_pooled"]} == {"Bladder", "PenileBulb"}
    assert {r["set"] for r in e["language_gap"]} == {"DE_C2", "ES_C2"}
    out = tmp_path / "analysis"
    rep = (out / "report_tum_pelvis.md").read_text()
    for s in ("## 1 Retention", "## 2 Per OAR", "## 3 Gap to English", "## 4 Organs trained as 'empty' (Kidney_L)",
              "## 6 By patient group", "## 7 Consistency", "Non-inferior in 4 of 4 prompt sets",
              "the suppression reaches beyond the trained strings", "fig9_negative_transfer_tum_pelvis.png"):
        assert s in rep, s
    for f in ("fig1_language_gap_tum_pelvis.png", "fig10_by_group_tum_pelvis.png", "fig11_by_adapter_tum_pelvis.png",
              "fig3_per_oar_heatmap_tum_pelvis.png", "by_group_tum_pelvis.csv", "language_gap_tum_pelvis.csv"):
        assert (out / f).exists(), f


def test_surface_metrics_carried_and_tabulated(tmp_path):
    """NSD at 1/2/3 mm and APL reach contours_<cohort>.csv and surface_by_set_<cohort>.csv; evaluations
    without these columns give NaN instead of failing."""
    zs, ft = [], []
    for i in range(12):
        case = f"case_{i}"
        for s, pen in (("EN_C2", 0.0), ("FA_C2", 0.3)):
            base = dict(case=case, structure="Parotid_L", set=s, language=s[:2], level="C2", pred_empty=0,
                        agree_ref_dice="" if s == "EN_C2" else 0.8, gt_path_cm=40.0)
            z = dict(base, dice=0.8 - pen, nsd_1mm=0.6 - pen, nsd_2mm=0.8 - pen, nsd_3mm=0.9 - pen,
                     hd95_mm=3.0, apl_1mm_cm=10.0 + 20 * pen, rel_apl_1mm=0.25 + 0.5 * pen)
            f = dict(z, dice=z["dice"] + 0.05, nsd_1mm=z["nsd_1mm"] + 0.1, apl_1mm_cm=z["apl_1mm_cm"] - 2.0,
                     rel_apl_1mm=z["rel_apl_1mm"] - 0.05)
            zs.append(z); ft.append(f)
    ct = FA.contour_table(zs, ft)
    assert {"zs_nsd_1mm", "ft_nsd_3mm", "delta_apl_1mm_cm", "gt_path_cm"} <= set(ct[0])
    tab = {r["set"]: r for r in FA.surface_by_set(ct, n_boot=200)}
    assert abs(tab["EN_C2"]["delta_nsd_1mm"] - 0.1) < 1e-9
    assert abs(tab["FA_C2"]["zs_apl_1mm_cm"] - 16.0) < 1e-9
    assert abs(tab["FA_C2"]["delta_rel_apl_1mm"] + 0.05) < 1e-9
    assert tab["EN_C2"]["delta_apl_1mm_cm_lo"] <= -2.0 <= tab["EN_C2"]["delta_apl_1mm_cm_hi"]
    # an evaluation without the new columns
    old = [{k: v for k, v in r.items() if k not in ("nsd_1mm", "nsd_3mm", "apl_1mm_cm", "rel_apl_1mm")}
           for r in zs]
    tab = {r["set"]: r for r in FA.surface_by_set(FA.contour_table(old, old), n_boot=50)}
    assert np.isnan(tab["EN_C2"]["zs_nsd_1mm"]) and abs(tab["EN_C2"]["zs_nsd_2mm"] - 0.8) < 1e-9


def test_exclude_cases_everywhere(tmp_path):
    """--exclude-cases leaves the cases out of every table, including seeds, learning curve and the benchmark check."""
    cases = make_fake_root(tmp_path)
    dup = tmp_path / "dup.csv"
    dup.write_text(f"group,case\n1,{cases[0]}\n1,{cases[7]}\n2,{cases[3]}\n2,{cases[4]}\n")
    assert FA.read_exclude_cases([f"tum=@{dup}:all"])["tum"] == {cases[0], cases[7], cases[3], cases[4]}
    assert FA.read_exclude_cases([f"tum=@{dup}:surplus"])["tum"] == {cases[7], cases[4]}
    full = FA.run_all(tmp_path, out=tmp_path / "a_full", n_boot=200, figures=False)
    FA.EXCLUDE_CASES = FA.read_exclude_cases([f"tum=@{dup}:all"])
    try:
        part = FA.run_all(tmp_path, out=tmp_path / "a_dedup", n_boot=200, figures=False)
        seen = {r["case"] for r in FC.read_rows(tmp_path / "a_dedup" / "contours_tum.csv")}
        assert len(seen) == len(cases) - 4 and not seen & {cases[0], cases[7], cases[3], cases[4]}
        n_full = sum(int(r["n_contours"]) for r in full["seeds"])
        n_part = sum(int(r["n_contours"]) for r in part["seeds"])
        assert 0 < n_part < n_full                                    # per-run tables are filtered as well
        assert len(FA.load_zs(tmp_path, "tum")) == len(seen) * len(C.OARS_HN) * len(SETS)
    finally:
        FA.EXCLUDE_CASES = {}
    assert {r["case"] for r in FC.read_rows(tmp_path / "a_full" / "contours_tum.csv")} == set(cases)
