"""ft_sensitivity.py on synthetic result files (no model, no patient data)."""
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ft_common as FC  # noqa: E402
import ft_config as C  # noqa: E402
import ft_sensitivity as S  # noqa: E402

LR = 1e-4
RUNS = [f"fold{k}_seed0_lr0.0001" for k in range(5)]
HN_CASES = [f"h{i:02d}" for i in range(20)]
PV_CASES = [f"p{i:02d}" for i in range(12)]


def _prompt(region, lang, s, level):
    d = C.PROMPT_DIR / ("pelvis" if region == "pelvis" else "") / C.LANGUAGE_FILES[lang]
    return json.loads(d.read_text(encoding="utf-8"))["prompts"][s][level]


def _row(cohort, case, s, st, dice, run=""):
    lang, level = st.split("_")
    return dict(cohort=cohort, model="ft" if run else "zs", run=run or "zeroshot", case=case, structure=s, set=st,
                language=lang, level=level, prompt="x", dice=dice, nsd_2mm=dice, hd95_mm=10 * (1 - dice),
                pred_empty=int(dice == 0), agree_ref_dice=dice, gt_path_cm=10)


def _results(root, cohort, value, hn=True):
    """value(case index, structure, set, model) -> Dice. TUM: one adapter per case; elsewhere all five."""
    cases, structs = (HN_CASES, ["SpinalCord", "Brainstem"]) if hn else (PV_CASES, ["Rectum", "Bladder"])
    sets = ["EN_C2", "DE_C2"]
    zs = [_row(cohort, c, s, st, value(i, s, st, "zs")) for i, c in enumerate(cases) for s in structs for st in sets]
    (root / "zeroshot" / cohort).mkdir(parents=True, exist_ok=True)
    FC.write_rows(root / "zeroshot" / cohort / "results.csv", zs)
    for k, r in enumerate(RUNS):
        ft = [_row(cohort, c, s, st, value(i, s, st, "ft"), run=r) for i, c in enumerate(cases)
              if cohort != "tum" or i % 5 == k for s in structs for st in sets]
        (root / "runs" / r / "eval" / cohort).mkdir(parents=True, exist_ok=True)
        FC.write_rows(root / "runs" / r / "eval" / cohort / "results.csv", ft)


def _primary(root):
    for k, r in enumerate(RUNS):
        d = root / "runs" / r
        d.mkdir(parents=True)
        (d / "config.json").write_text(json.dumps(dict(fold=k, seed=0, lr=LR, n_train=0)))
        (d / "adapter_best.pt").write_text("weights")
    (root / "lr_choice.json").write_text(json.dumps(dict(lr=LR)))
    (root / "splits.json").write_text("{}")
    (root / "text_embeddings.json").write_text("{}")
    base = lambda i, s, st, m: 0.0 if (s, st) == ("Rectum", "DE_C2") else (  # noqa: E731
        (0.5 if (s, st) == ("SpinalCord", "DE_C2") else 0.8) + 0.001 * i + (0.02 if m == "ft" else 0))
    _results(root, "tum", base)
    _results(root, "tum_pelvis", base, hn=False)
    return base


def _table(path):
    rows = [("ALT01", "pelvis", "Rectum", "DE", "C2 name", _prompt("pelvis", "DE", "Rectum", "C2"), "Rektum", "TEST"),
            ("ALT02", "pelvis", "Bag_Bowel", "DE", "C2 name", _prompt("pelvis", "DE", "BowelBag", "C2"), "Darm",
             "TEST (low priority; out of range)"),
            ("ALT57", "head and neck", "SpinalCord", "DE", "C2 name", _prompt("hn", "DE", "SpinalCord", "C2"), "Myelon", "TEST"),
            ("ALT35", "head and neck", "SpinalCord", "DE", "C2 name", _prompt("hn", "DE", "SpinalCord", "C2"),
             "Medulla spinalis", "TEST (optional; Latin)"),
            ("ALT75", "head and neck", "Brainstem", "DE", "C2 name", "Hirnstamm", "(no change)", "NO TEST")]
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "region", "structure_id", "language", "level", "original", "alternative", "action",
                    "alternative_text_by", "source"])
        for r in rows:
            w.writerow(list(r) + ["reviewer", "test"])
    return path


def _ns(**kw):
    return SimpleNamespace(**kw)


def test_build(tmp_path):
    root, out = tmp_path / "root", tmp_path / "sens"
    _primary(root)
    alt = _table(tmp_path / "alt.csv")
    S.cmd_build(_ns(csv=alt, root=root, out=out, prompts_hn=None, prompts_pelvis=None))
    de = json.loads((out / "preferred/prompts_hn" / C.LANGUAGE_FILES["DE"]).read_text(encoding="utf-8"))["prompts"]
    orig = json.loads((C.PROMPT_DIR / C.LANGUAGE_FILES["DE"]).read_text(encoding="utf-8"))["prompts"]
    assert de["SpinalCord"]["C2"] == "Myelon"
    assert {(s, lv) for s in orig for lv in orig[s] if de[s][lv] != orig[s][lv]} == {("SpinalCord", "C2")}
    lat = json.loads((out / "latin/prompts_hn" / C.LANGUAGE_FILES["DE"]).read_text(encoding="utf-8"))["prompts"]
    assert lat["SpinalCord"]["C2"] == "Medulla spinalis"
    pv = json.loads((out / "preferred/prompts_pelvis" / C.LANGUAGE_FILES["DE"]).read_text(encoding="utf-8"))["prompts"]
    assert pv["Rectum"]["C2"] == "Rektum" and pv["BowelBag"]["C2"] == "Darm"
    assert (out / "preferred/prompts_pelvis/structures_crop_z.txt").exists()
    assert (out / "preferred/sets_hn.txt").read_text() == "DE_C2" and not (out / "latin/sets_pelvis.txt").exists()
    sh = out / "preferred/root"
    assert (sh / "runs" / RUNS[0] / "adapter_best.pt").is_symlink() and (sh / "splits.json").is_symlink()
    assert not (sh / "text_embeddings.json").is_symlink()                    # a copy: the primary cache is not written
    assert (out / "main_runs.txt").read_text().split(",") == RUNS
    assert len(list(csv.DictReader(open(out / "manifest.csv", encoding="utf-8")))) == 4
    before = sorted(p.name for p in root.rglob("*"))
    S.cmd_build(_ns(csv=alt, root=root, out=out, prompts_hn=None, prompts_pelvis=None))      # can be repeated
    assert sorted(p.name for p in root.rglob("*")) == before


def test_build_refuses_a_wrong_original(tmp_path):
    root = tmp_path / "root"
    _primary(root)
    alt = _table(tmp_path / "alt.csv")
    alt.write_text(alt.read_text(encoding="utf-8-sig").replace("Mastdarm", "Mastdarm "), encoding="utf-8-sig")
    S.cmd_build(_ns(csv=alt, root=root, out=tmp_path / "ok", prompts_hn=None, prompts_pelvis=None))   # blanks are trimmed
    alt.write_text(alt.read_text(encoding="utf-8-sig").replace("Mastdarm ", "Enddarm"), encoding="utf-8-sig")
    with pytest.raises(SystemExit):
        S.cmd_build(_ns(csv=alt, root=root, out=tmp_path / "bad", prompts_hn=None, prompts_pelvis=None))


def test_compare(tmp_path, capsys):
    root, out = tmp_path / "root", tmp_path / "sens"
    base = _primary(root)
    alt = _table(tmp_path / "alt.csv")
    S.cmd_build(_ns(csv=alt, root=root, out=out, prompts_hn=None, prompts_pelvis=None))
    new = lambda i, s, st, m: (0.7 if (s, st) == ("Rectum", "DE_C2") else 0.55 if (s, st) == ("SpinalCord", "DE_C2")  # noqa: E731
                               else 0.8) + 0.001 * i + (0.02 if m == "ft" else 0)
    _results(out / "preferred/root", "tum", new)
    _results(out / "preferred/root", "tum_pelvis", new, hn=False)
    _results(out / "latin/root", "tum", base)                                # the Latin form changes nothing
    S.cmd_compare(_ns(csv=alt, root=root, out=out, exclude_pairs=[], exclude_cases=[]))
    res = list(csv.DictReader(open(out / "results/sensitivity_results.csv", encoding="utf-8")))
    get = lambda i, m, v="preferred": next(r for r in res if r["id"] == i and r["model"] == m and r["variant"] == v)  # noqa: E731
    r = get("ALT01", "zs")
    assert r["cohort"] == "tum_pelvis" and r["n_patients"] == "12" and abs(float(r["delta_dice"]) - 0.7055) < 1e-6
    assert r["empty_pct_original"] == "100.0" and r["empty_pct_alternative"] == "0.0"
    assert r["fail_pct_original"] == "100.0" and r["fail_pct_alternative"] == "0.0" and r["delta_fail_pct"] == "-100.0"
    assert abs(float(r["gap_original"]) + 0.8055) < 1e-6 and r["gap_closed_pct"] == "88" and r["ci_excludes_zero"] == "1"
    r = get("ALT57", "zs")
    assert r["cohort"] == "tum" and r["n_patients"] == "20" and abs(float(r["delta_dice"]) - 0.05) < 1e-6
    assert r["within_margin"] == "0" and r["p_holm"] != "" and float(r["p_holm"]) < 0.01
    assert abs(float(get("ALT57", "ft")["dice_alternative"]) - (0.55 + 0.0095 + 0.02)) < 1e-6 and get("ALT57", "ft")["p_holm"] == ""
    lat = get("ALT35", "zs", "latin")
    assert float(lat["delta_dice"]) == 0 and lat["within_margin"] == "1" and lat["p_holm"] == ""
    assert not any(r["id"] in ("ALT02", "ALT75") for r in res)                # no bowel-bag results, no untested row
    rep = list(csv.DictReader(open(out / "results/sensitivity_reproduction.csv", encoding="utf-8")))
    assert rep and all(float(r["max_abs_diff"]) == 0 and float(r["share_within_0_001"]) == 1 for r in rep)
    # the complete prompt sets with the alternative terms
    ss = list(csv.DictReader(open(out / "results/sensitivity_sets.csv", encoding="utf-8")))
    s = next(r for r in ss if (r["variant"], r["cohort"], r["set"], r["model"], r["scope"]) == ("preferred", "tum", "DE_C2", "zs", "all"))
    assert s["n_oars"] == "2" and s["n_oars_changed"] == "1" and s["n_patients"] == "20" and s["n_contours"] == "40"
    assert abs(float(s["dice_as_run"]) - 0.6595) < 1e-6 and abs(float(s["dice_alternative"]) - 0.6845) < 1e-6
    assert abs(float(s["delta_dice"]) - 0.025) < 1e-6 and abs(float(s["dice_english"]) - 0.8095) < 1e-6
    assert abs(float(s["gap_as_run"]) + 0.15) < 1e-6 and abs(float(s["gap_alternative"]) + 0.125) < 1e-6 and s["gap_closed_pct"] == "17"
    s = next(r for r in ss if (r["variant"], r["cohort"], r["model"]) == ("preferred", "tum_pelvis", "zs"))
    assert s["scope"] == "all" and s["fail_pct_as_run"] == "50.0" and s["fail_pct_alternative"] == "0.0"
    assert next(r for r in ss if r["variant"] == "latin" and r["model"] == "zs")["delta_dice"] == "0.000000"
    printed = capsys.readouterr().out
    assert not any(c in printed for c in HN_CASES + PV_CASES)                 # aggregates only
    # duplicates: all cases of a group, or all but one
    dup = tmp_path / "dup.csv"
    dup.write_text("group,case\n1,h00\n1,h01\n2,p00\n2,p05\n")
    S.cmd_compare(_ns(csv=alt, root=root, out=out, exclude_pairs=[], exclude_cases=[f"tum=@{dup}:all", f"tum_pelvis=@{dup}:surplus"]))
    res = list(csv.DictReader(open(out / "results/sensitivity_results.csv", encoding="utf-8")))
    assert next(r for r in res if r["id"] == "ALT57" and r["model"] == "zs")["n_patients"] == "18"
    assert next(r for r in res if r["id"] == "ALT01" and r["model"] == "zs")["n_patients"] == "11"
    scope = tmp_path / "scope.txt"
    scope.write_text("case,structure\np01,Rectum\np02,Rectum\n")
    S.cmd_compare(_ns(csv=alt, root=root, out=out, exclude_pairs=[f"tum_pelvis=@{scope}"], exclude_cases=[]))
    res = list(csv.DictReader(open(out / "results/sensitivity_results.csv", encoding="utf-8")))
    assert next(r for r in res if r["id"] == "ALT01" and r["model"] == "zs")["n_patients"] == "10"
