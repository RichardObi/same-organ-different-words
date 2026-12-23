"""End-to-end: the whole protocol through the command line, on CPU, with a small real
VoxTellModel and synthetic cohorts (training cohort + an external cohort)."""

import json

import numpy as np
import pytest
import SimpleITK as sitk

import conftest as T
import exp_ft
import ft_analysis as FA
import ft_common as FC
import ft_data as FD
import ft_eval as FE
import ft_prompts as FP
import voxtell_lora as VL

FAST = ["--iterations", "4", "--val-every", "2", "--n-val-patches", "3", "--log-every", "2",
        "--batch-size", "1", "--workers", "0", "--warmup", "1"]
STRUCT = ",".join(T.LAYOUT)


def run(*argv):
    exp_ft.main([str(a) for a in argv])


@pytest.fixture
def external(tmp_path):
    root = tmp_path / "ext"
    for i in range(3):
        T.make_case(root, f"case_{i + 1:02d}", size=(70, 70, 36), spacing=(0.9, 0.9, 2.0), flip=bool(i % 2),
                    seed=100 + i)
    return root


def test_full_protocol(cohort, external, tmp_path, predictor_factory):
    root = tmp_path / "res"
    run("splits", "--data", cohort, "--root", root, "--structures", STRUCT)
    sp = json.loads((root / "splits.json").read_text())
    assert len(sp["cases"]) == 10 and sp["n_folds"] == 5
    # rerun is a no-op; a different split is refused
    run("splits", "--data", cohort, "--root", root, "--structures", STRUCT)
    with pytest.raises(SystemExit):
        run("splits", "--data", cohort, "--root", root, "--structures", STRUCT, "--split-seed", "3")

    run("prepare", "--root", root, "--embed", "--sets", "EN_C2,DE_C2,FA_C2,TG263")
    assert len(list((root / "cache").glob("*_meta.json"))) == 10
    emb = json.loads((root / "text_embeddings.json").read_text())
    assert "left parotid gland" in emb and "linke ohrspeicheldrüse" in emb and "leber" in emb

    # dry run: nothing written
    run("train", "--root", root, "--fold", "0", "--lr", "5e-4", *FAST, "--dry-run", "2")
    assert not (root / "runs" / "fold0_seed0_lr0.0005" / "config.json").exists()

    # LR sanity on fold 0, then all folds with the chosen LR, plus a second seed and a K run
    run("lr-sanity", "--root", root, "--fold", "0", "--candidates", "1e-4", "5e-4", *FAST)
    choice = json.loads((root / "lr_choice.json").read_text())
    assert choice["lr"] in (1e-4, 5e-4)
    lr = choice["lr"]
    for k in range(5):
        run("train", "--root", root, "--fold", k, "--lr", "auto", *FAST)
    run("train", "--root", root, "--fold", 0, "--lr", "auto", "--seeds", "1", *FAST)
    run("train", "--root", root, "--fold", 0, "--lr", "auto", "--n-train", "3", *FAST)
    rd = root / "runs" / f"fold0_seed0_lr{lr:g}"
    for f in ("config.json", "train_log.csv", "adapter_best.pt", "adapter_final.pt", "checkpoint_latest.pt"):
        assert (rd / f).exists(), f
    cfg = json.loads((rd / "config.json").read_text())
    assert cfg["lora"]["rank"] == 16 and cfg["lora"]["pd_targets"] == ["attn", "mlp", "proj"]
    assert cfg["n_neg"] == 1 and cfg["n_pos"] == 2
    log = FC.read_rows(rd / "train_log.csv")
    vals = [r for r in log if r["kind"] == "val"]
    assert vals[0]["iter"] == "0" and len(vals) == 3
    assert all(np.isfinite(float(r["train_loss"])) for r in log if r["kind"] == "train")
    # finished runs are not retrained
    mtime = (rd / "adapter_final.pt").stat().st_mtime
    run("train", "--root", root, "--fold", 0, "--lr", "auto", *FAST)
    assert (rd / "adapter_final.pt").stat().st_mtime == mtime

    # evaluation: TUM test folds, then the external cohort with every fold's adapter
    sets = "EN_C2,DE_C2,FA_C2,EN_C3,TG263"
    main = [f"fold{k}_seed0_lr{lr:g}" for k in range(5)]
    for r in main + [f"fold0_seed1_lr{lr:g}", f"fold0_seed0_lr{lr:g}_K3"]:
        run("eval", "--root", root, "--cohort", "tum", "--run", r, "--sets", sets, "--save-masks", "all")
    run("eval", "--root", root, "--cohort", "ext", "--data", external, "--cases", "all", "--run", ",".join(main),
        "--sets", sets)
    zs = FC.read_rows(root / "zeroshot" / "tum" / "results.csv")
    assert {r["case"] for r in zs} == set(sp["cases"])
    ft0 = FC.read_rows(rd / "eval" / "tum" / "results.csv")
    assert {r["case"] for r in ft0} == set(cfg["split"]["test"])
    assert {r["set"] for r in ft0} == set(sets.split(","))
    assert all(r["agree_ref_dice"] != "" for r in ft0 if r["set"] in ("DE_C2", "FA_C2", "TG263"))
    assert all(r["agree_ref_dice"] == "" for r in ft0 if r["set"] in ("EN_C2", "EN_C3"))
    assert any((rd / "eval" / "tum" / "masks").rglob("*.seg.nrrd"))
    ext_ft = FC.read_rows(root / "runs" / main[2] / "eval" / "ext" / "results.csv")
    assert {r["case"] for r in ext_ft} == {"case_01", "case_02", "case_03"}
    # evaluating a training case of a run as "tum" is refused
    with pytest.raises(SystemExit):
        run("eval", "--root", root, "--cohort", "tum", "--run", main[0], "--cases", cfg["split"]["train"][0])
    # rerun skips finished cases (no new rows, same file)
    before = (rd / "eval" / "tum" / "results.csv").read_text()
    run("eval", "--root", root, "--cohort", "tum", "--run", main[0], "--sets", sets)
    assert (rd / "eval" / "tum" / "results.csv").read_text() == before

    run("check-batch", "--root", root, "--structures", STRUCT)
    cb = json.loads((root / "check_batch.json").read_text())
    assert cb["max_abs_logit_diff"] <= 2e-3 * max(1.0, cb["max_abs_logit"]) and cb["min_dice"] > 0.999

    run("analyse", "--root", root, "--n-boot", "200")
    an = root / "analysis"
    for f in ("primary_gap.csv", "delta_by_set_tum.csv", "delta_by_set_ext.csv", "cell_grid.csv",
              "per_oar_tum.csv", "retention.csv", "translate_comparator.csv", "selfcheck.csv",
              "training_summary.csv", "seeds.csv", "learning_curve.csv", "fig1_language_gap.png",
              "fig2_delta_by_set.png", "fig5_training_curves.png"):
        assert (an / f).exists(), f
    prim = FC.read_rows(an / "primary_gap.csv")
    assert {r["set"] for r in prim} == {"DE_C2", "FA_C2", "TG263"}
    assert all(int(r["n_patients"]) == 10 for r in prim)
    ret = FC.read_rows(an / "retention.csv")
    assert {r["cohort"] for r in ret} == {"ext"} and all(r["n_adapters"] == "5" for r in ret)
    seeds = FC.read_rows(an / "seeds.csv")
    assert {r["seed"] for r in seeds} == {"0", "1"}
    lc = FC.read_rows(an / "learning_curve.csv")
    assert {r["n_train"] for r in lc} == {"3", str(len(cfg["split"]["train"]))}


def test_zero_shot_equals_voxtell(cohort, tmp_path):
    """Adapters switched off reproduce VoxTell's own predict_single_image exactly, and
    the evaluation path scores what VoxTell writes."""
    import torch
    p = T.tiny_predictor()
    plain = T.tiny_predictor()
    cfg = VL.default_config(modules=["prompt_decoder"], pd_targets=["attn", "mlp", "proj"], rank=4, alpha=8.0)
    targets = VL.inject_lora(p.network, cfg)
    for t in targets:
        for B in t["lora"].B:
            torch.nn.init.normal_(B, 0, 0.3)
    VL.set_lora_enabled(targets, False)
    case = "case_102"                                          # flipped axes
    ct = FD.discover_cases(cohort)[case]
    prompts = ["left parotid gland", "brainstem", "spinal cord"]
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        _, data, props = FD.read_ct_as_voxtell(ct, tmp)
        ref = plain.predict_single_image(data, prompts)
        data_t, bbox, shape, props = FE.prepare_case(p, ct, tmp)
        ours = FE.predict_masks(p, data_t, bbox, shape, prompts)
        assert np.array_equal(ref, ours)
        VL.set_lora_enabled(targets, True)
        ft = FE.predict_masks(p, data_t, bbox, shape, prompts)
        assert not np.array_equal(ft, ours)
        # VoxTell's writer puts the mask back on the original CT grid
        img = FE.mask_to_image(ours[0], props, tmp)
        ct_img = sitk.ReadImage(str(ct))
        assert img.GetSize() == ct_img.GetSize()
        np.testing.assert_allclose(img.GetOrigin(), ct_img.GetOrigin(), atol=1e-3)
        np.testing.assert_allclose(img.GetDirection(), ct_img.GetDirection(), atol=1e-6)


def test_eval_scores_an_oracle_perfectly(cohort, tmp_path, monkeypatch):
    """If the network predicted the GT exactly, every metric is perfect: checks the
    orientation and grid round trip of the evaluation."""
    import tempfile
    p = T.tiny_predictor()
    structures = list(T.LAYOUT)
    data_root = cohort

    def oracle(predictor, data_t, bbox, orig_shape, prompts):
        out = []
        for pr in prompts:
            s = next(k for k in structures if FP.prompt_set("EN_C2", structures)["prompts"][k] == pr)
            with tempfile.TemporaryDirectory() as tmp:
                ct = sitk.ReadImage(str(FD.discover_cases(data_root)[oracle.case]))
                m = FD.read_mask_on_ct_grid(FD.gt_path(data_root, oracle.case, s), ct, tmp)
            out.append(m.astype(np.uint8))
        return np.stack(out)

    monkeypatch.setattr(FE, "predict_masks", oracle)
    sets = [FP.prompt_set("EN_C2", structures)]
    for case in ("case_101", "case_102"):
        oracle.case = case
        FE.evaluate_cohort(p, [], cohort="o", data_root=data_root, cases=[case], structures=structures,
                           sets=sets, zs_dir=tmp_path / f"o_{case}", zs_stamp={"x": 1})
        rows = FC.read_rows(tmp_path / f"o_{case}" / "results.csv")
        assert rows and all(float(r["dice"]) == 1.0 and float(r["nsd_1mm"]) == 1.0 for r in rows), case


def test_analysis_statistics():
    rng = np.random.default_rng(0)
    # Holm against a hand computation
    assert np.allclose(FA.holm([0.01, 0.04, 0.03, np.nan]), [0.03, 0.06, 0.06, np.nan], equal_nan=True)
    # AUROC: perfect, inverted, random ties
    assert FA.auroc([0.1, 0.2, 0.9, 0.8], [0, 0, 1, 1]) == 1.0
    assert FA.auroc([0.9, 0.8, 0.1, 0.2], [0, 0, 1, 1]) == 0.0
    assert FA.auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    # cluster bootstrap CI covers the mean, is wider with fewer clusters
    v = rng.normal(0.1, 0.05, 300)
    cl = np.repeat(np.arange(30), 10)
    m, lo, hi, n, k = FA.cluster_bootstrap_mean(v, cl, 500)
    assert lo < m < hi and n == 300 and k == 30
    # primary gap on synthetic contours: language gap -0.2 shrinks to -0.05
    rows = []
    for case in range(40):
        for st in ("A", "B", "C"):
            base = rng.uniform(0.6, 0.9)
            for s, zs, ft in (("EN_C2", base, base + 0.02), ("FA_C2", base - 0.2, base - 0.03),
                              ("DE_C2", base - 0.05, base + 0.02)):
                rows.append(dict(case=f"c{case}", structure=st, set=s, zs_dice=zs + rng.normal(0, 0.01),
                                 ft_dice=ft + rng.normal(0, 0.01)))
    prim = {r["set"]: r for r in FA.primary_gap(rows, 500)}
    assert abs(prim["FA_C2"]["gap_zs"] + 0.2) < 0.01 and abs(prim["FA_C2"]["gap_ft"] + 0.05) < 0.01
    assert abs(prim["FA_C2"]["delta_gap"] - 0.15) < 0.01 and prim["FA_C2"]["p_holm"] < 1e-3
    assert 70 < prim["FA_C2"]["gap_closed_pct"] < 80
    assert prim["FA_C2"]["delta_gap_lo"] < 0.15 < prim["FA_C2"]["delta_gap_hi"]


def test_resume_and_settings_guard(cohort, tmp_path, predictor_factory):
    import torch
    root = tmp_path / "res"
    run("splits", "--data", cohort, "--root", root, "--structures", STRUCT)
    run("train", "--root", root, "--fold", "1", "--lr", "5e-4", *FAST)
    rd = root / "runs" / "fold1_seed0_lr0.0005"
    latest = torch.load(rd / "adapter_latest.pt", weights_only=False)["lora"]
    final = torch.load(rd / "adapter_final.pt", weights_only=False)["lora"]
    assert all(torch.equal(latest[k], final[k]) for k in final)
    # a crash after the last checkpoint: resume restores adapters and optimiser, then finishes
    (rd / "adapter_final.pt").unlink()
    run("train", "--root", root, "--fold", "1", "--lr", "5e-4", *FAST)
    again = torch.load(rd / "adapter_final.pt", weights_only=False)["lora"]
    assert all(torch.equal(again[k], final[k]) for k in final)
    # resuming with other settings is refused; other workers are fine
    (rd / "adapter_final.pt").unlink()
    with pytest.raises(SystemExit):
        run("train", "--root", root, "--fold", "1", "--lr", "5e-4", *FAST, "--rank", "8")
    fast_w = [a if a != "0" or FAST[i - 1] != "--workers" else "1" for i, a in enumerate(FAST)]
    run("train", "--root", root, "--fold", "1", "--lr", "5e-4", *fast_w)
    assert (rd / "adapter_final.pt").exists()
