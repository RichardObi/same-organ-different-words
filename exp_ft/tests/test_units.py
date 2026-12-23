"""Unit tests: configuration, prompts, splits, preprocessing geometry, sampler, LoRA, loss."""

import math

import numpy as np
import pytest

import conftest as T
import ft_config as C
import ft_data as FD
import ft_prompts as FP
import ft_train as FT
import voxtell_lora as VL


# ----------------------------------------------------------------------------- config / prompts

def test_negatives_never_name_pelvic_structures():
    C.check_negatives()
    for lang in C.TRAIN_LANGUAGES:
        assert lang in C.OUTSIDE_FOV_NEGATIVES
    # every pelvic prompt word of the template is caught by the forbidden list
    import re
    hit = lambda w: any(re.search(r"\b" + re.escape(f), w.lower()) for f in C.FORBIDDEN_NEGATIVE_WORDS)
    for w in ("urinary bladder", "rectum", "prostate gland", "left femoral head", "Harnblase", "anal canal"):
        assert hit(w), w
    for w in ("gallbladder", "Gallenblase", "liver"):
        assert not hit(w), w


def test_negatives_do_not_collide_with_oar_prompts():
    oar_texts = set()
    for code in C.LANGUAGE_FILES:
        _, table = FP.load_language(code)
        for v in table.values():
            oar_texts |= {t.lower() for t in v.values()}
    assert not oar_texts & {t.lower() for t in C.all_negatives()}


def test_prompt_sets():
    s = list(C.OARS_HN)
    en = FP.prompt_set("EN_C2", s)
    assert en["prompts"]["Parotid_L"] == "left parotid gland" and len(en["prompts"]) == 14
    tg = FP.prompt_set("TG263", s)
    assert tg["prompts"]["OpticNrv_L"] == "OpticNrv_L" and tg["language"] == C.TG263
    fa = FP.prompt_set("FA_C3", s)
    assert len(fa["prompts"]) == 14
    with pytest.raises(ValueError):
        FP.parse_set_name("EN")
    tp = FP.training_prompts(s)
    assert set(tp) == {"EN", "DE"} and all(len(v) == 1 for v in tp["EN"].values())
    assert tp["DE"]["Parotid_L"] == ["linke Ohrspeicheldrüse"]


def test_classify_and_reference():
    assert FP.classify_set("EN_C2") == dict(language_seen=True, wording_seen=True,
                                            cell="seen language / seen wording")
    assert FP.classify_set("DE_C3")["wording_seen"] is False
    assert FP.classify_set("FA_C2")["language_seen"] is False
    assert FP.classify_set("TG263") == dict(language_seen=True, wording_seen=False,
                                            cell="seen language / unseen wording")
    assert FP.reference_set_for("DE_C3") == "EN_C3"
    assert FP.reference_set_for("TG263") == "EN_C2"
    assert FP.reference_set_for("EN_C2") == "EN_C2"


# ----------------------------------------------------------------------------- splits

def test_folds_and_splits():
    cases = [f"case_{i}" for i in range(100, 417)]                     # 317 patients
    folds = FD.make_folds(cases, 5, 0)
    assert sorted(sum(folds, [])) == sorted(cases)
    assert all(not set(a) & set(b) for i, a in enumerate(folds) for b in folds[i + 1:])
    assert folds == FD.make_folds(list(reversed(cases)), 5, 0)          # order-independent
    for k in range(5):
        sp = FD.make_split(cases, k, 5, 0, 0.10)
        assert set(sp["test"]) == set(folds[k])
        assert not (set(sp["train"]) & set(sp["val"]))
        assert len(sp["train"]) + len(sp["val"]) + len(sp["test"]) == 317
        assert 24 <= len(sp["val"]) <= 27
    a = FD.make_split(cases, 0, n_train=50, subset_seed=0)
    b = FD.make_split(cases, 0, n_train=50, subset_seed=1)
    full = FD.make_split(cases, 0)
    assert len(a["train"]) == 50 and set(a["train"]) <= set(full["train"])
    assert a["val"] == full["val"] == b["val"] and a["test"] == full["test"]
    assert a["train"] != b["train"]
    with pytest.raises(ValueError):
        FD.make_split(cases, 5)


# ----------------------------------------------------------------------------- preprocessing

def test_preprocess_matches_voxtell_and_aligns_masks(cohort, tmp_path):
    p = T.tiny_predictor()
    structures = list(T.LAYOUT)
    ct = FD.discover_cases(cohort)
    for case in ("case_101", "case_102", "case_103"):          # case_102 is flipped, case_103 has an empty GT
        meta = FD.preprocess_case(case, ct[case], cohort, structures, tmp_path / "cache")
        img = np.load(tmp_path / "cache" / f"{case}_img.npy").astype(np.float32)
        # identical to VoxTellPredictor.preprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            _, data, props = FD.read_ct_as_voxtell(ct[case], tmp)
        ref, bbox, shape = p.preprocess(data)
        lo, hi = meta["region_lo"], meta["region_hi"]
        np.testing.assert_allclose(img, ref.numpy()[0][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], atol=2e-3, rtol=2e-3)
        # painted organ voxels coincide with the masks
        cd = FD.CaseData(tmp_path / "cache", case, meta)
        hu_thr = img.max() * 0.8
        for s in meta["present"]:
            bb, crop, _ = cd.masks[s]
            sub = img[bb[0, 0]:bb[0, 1], bb[1, 0]:bb[1, 1], bb[2, 0]:bb[2, 1]]
            assert (sub[crop] > hu_thr).mean() > 0.99, (case, s)
        # laterality: VoxTell arrays are RAS (x index grows towards the patient's right)
        xl = cd.masks["Parotid_L"][0][2].mean()
        xr = cd.masks["Parotid_R"][0][2].mean()
        assert xl < xr, case
        if case == "case_103":
            assert "Bone_Mandible" in meta["absent"]
        if case == "case_101":
            assert "Cochlea_L" in meta["unknown"]
    # cache reuse
    m2 = FD.preprocess_case("case_101", ct["case_101"], cohort, structures, tmp_path / "cache")
    assert m2 == FD.preprocess_case("case_101", ct["case_101"], cohort, structures, tmp_path / "cache")


# ----------------------------------------------------------------------------- sampler

def _sampler(cohort, tmp_path, aug=None, cases=None):
    structures = list(T.LAYOUT)
    ct = FD.discover_cases(cohort)
    cases = cases or sorted(ct)[:4]
    metas = {c: FD.preprocess_case(c, ct[c], cohort, structures, tmp_path / "cache") for c in cases}
    tp = FP.training_prompts(structures)
    neg = FP.negative_prompts()
    texts = [t for l in tp.values() for v in l.values() for t in v] + [t for v in neg.values() for t in v]
    index = {t.lower(): i for i, t in enumerate(sorted({t.lower() for t in texts}))}
    return FD.PatchSampler(tmp_path / "cache", metas, cases, tp, neg, index, (T.PATCH,) * 3, 2, 1, 0.85, aug), \
        metas, tp, neg, index


def test_sampler_labels(cohort, tmp_path):
    s, metas, tp, neg, index = _sampler(cohort, tmp_path)
    inv = {v: k for k, v in index.items()}
    rng = np.random.default_rng(0)
    langs = []
    neg_texts = {t.lower() for v in neg.values() for t in v}
    for _ in range(150):
        img, idx, tgt, spec = s.sample(rng, augment=False)
        assert img.shape == (1, T.PATCH, T.PATCH, T.PATCH) and tgt.shape == (3, T.PATCH, T.PATCH, T.PATCH)
        meta = metas[spec["case"]]
        for k, (kind, st, lang) in enumerate(zip(spec["kinds"], spec["structures"], spec["languages"])):
            text = inv[int(idx[k])]
            if kind == "neg":
                assert text in neg_texts and tgt[k].sum() == 0
            else:
                assert st in meta["present"], "absent / unknown structures are never prompted"
                assert text in {t.lower() for t in tp[lang][st]}
                langs.append(lang)
                # targets match the painted organ in the image
                if tgt[k].any():
                    assert (img[0][tgt[k] > 0] > img.max() * 0.8).mean() > 0.99
        assert sum(k == "neg" for k in spec["kinds"]) >= 1
    frac_en = np.mean([l == "EN" for l in langs])
    assert 0.4 < frac_en < 0.6


def test_spatial_identity_and_rotation(cohort, tmp_path):
    s, metas, *_ = _sampler(cohort, tmp_path, aug=dict(C.AUG))
    rng = np.random.default_rng(1)
    for _ in range(5):
        spec = s.sample_spec(rng, augment=False)
        a = s.render(spec)
        spec2 = dict(spec, angles=[0.0, 0.0, 0.0], scale=1.0 + 1e-12)
        spec2["scale"] = 1.0
        spec2["angles"] = [0.0, 0.0, 0.0]
        b = s.render(spec2)                         # goes through the grid_sample path
        np.testing.assert_allclose(a[0], b[0], atol=1e-4)
        assert np.array_equal(a[2], b[2])
    # a rotation keeps the image and the masks together
    n_checked = 0
    for _ in range(40):
        spec = s.sample_spec(rng, augment=False)
        spec["angles"] = [math.radians(14), math.radians(-5), math.radians(4)]
        spec["scale"] = 1.12
        img, idx, tgt = s.render(spec)
        plain = s.render(dict(spec, angles=None, scale=1.0))[2]
        for k in range(3):
            if tgt[k].sum() > 50:
                # bilinear partial-volume at the sphere borders costs a few voxels; a misregistration
                # of even one voxel costs far more than 15 %
                assert (img[0][tgt[k] > 0] > img.max() * 0.5).mean() > 0.85
                assert not np.array_equal(tgt[k], plain[k])        # the transform did something
                n_checked += 1
    assert n_checked > 5


def test_intensity_augment_keeps_shape_and_is_finite():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(32, 32, 32)).astype(np.float32)
    a = dict(C.AUG, p_noise=1, p_blur=1, p_brightness=1, p_contrast=1, p_lowres=1, p_gamma_invert=1, p_gamma=1)
    y = FD.intensity_augment(x, rng, a)
    assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all()


# ----------------------------------------------------------------------------- LoRA

def test_lora_targets_identity_and_toggle():
    import torch
    cfg = VL.default_config(modules=["prompt_decoder"], pd_targets=["attn", "mlp", "proj"], attn_proj="qkvo",
                            rank=4, alpha=8.0)
    base = T.tiny_model(0)
    m = T.tiny_model(0)
    targets = VL.inject_lora(m, cfg)
    names = [t["name"] for t in targets]
    assert not any("self_attn" in n for n in names)
    assert any(n.startswith("project_to_decoder_channels") for n in names)
    assert any(n.startswith("project_text_embed") for n in names)
    assert any(n.endswith("linear1") for n in names) and any(n.endswith("out_proj") for n in names)
    assert not any(n.startswith(("encoder", "decoder")) for n in names)
    train = [n for n, p in m.named_parameters() if p.requires_grad]
    assert train and all(".parametrizations." in n and n.split(".")[-2] in ("A", "B") for n in train)
    x = torch.randn(1, 1, 64, 64, 64)
    e = torch.randn(1, 3, T.EMB_DIM)
    with torch.no_grad():
        y0 = base(x, e)
        assert torch.equal(m(x, e), y0)                     # B = 0: identical at step 0
        for t in targets:
            for B in t["lora"].B:
                B.normal_(0, 0.5)
        y1 = m(x, e)
        assert not torch.allclose(y1, y0)
        VL.set_lora_enabled(targets, False)
        assert torch.equal(m(x, e), y0)                     # switched off: bit-identical to VoxTell
        VL.set_lora_enabled(targets, True)
        state = VL.lora_state(targets)
        m2 = T.tiny_model(0)
        t2 = VL.inject_lora(m2, cfg)
        VL.load_lora_state(t2, state)
        assert torch.allclose(m2(x, e), y1, atol=1e-6)


def test_prompts_do_not_interact():
    """VoxTell decodes every prompt on its own: batching prompts must not change a mask."""
    import torch
    m = T.tiny_model(3)
    x = torch.randn(1, 1, 64, 64, 64)
    e = torch.randn(1, 4, T.EMB_DIM)
    with torch.no_grad():
        together = m(x, e)
        for i in range(4):
            alone = m(x, e[:, i:i + 1])
            torch.testing.assert_close(alone[0, 0], together[0, i], atol=1e-5, rtol=1e-5)


# ----------------------------------------------------------------------------- loss / schedule

def test_loss_and_ds():
    import torch
    t = torch.zeros(1, 2, 16, 16, 16)
    t[0, 0, 4:8, 4:8, 4:8] = 1
    perfect = (t * 2 - 1) * 50
    assert float(FT.seg_loss(perfect, t)) < 1e-3
    # an empty-target channel adds only BCE, no Dice term
    only_neg = torch.full((1, 1, 16, 16, 16), -50.0)
    assert float(FT.seg_loss(only_neg, torch.zeros_like(only_neg))) < 1e-6
    w = FT.ds_weights(5)
    assert np.isclose(w.sum(), 1) and np.allclose(w[1:] / w[:-1], 0.5)
    d = FT.downsample_target(t, (8, 8, 8))
    assert d.shape[2:] == (8, 8, 8) and int(d.sum()) == 8
    outs = [perfect, FT.downsample_target(t, (8, 8, 8)) * 100 - 50]
    assert float(FT.ds_loss(outs, t)) < 1e-3


def test_lr_schedule():
    lrs = [FT.lr_at(i, 10000, 5e-4, 500) for i in range(10000)]
    assert np.isclose(lrs[499], 5e-4) and lrs[0] < lrs[100] < lrs[499]
    assert all(a >= b - 1e-15 for a, b in zip(lrs[500:], lrs[501:]))
    assert lrs[-1] < 1e-9 + 5e-4 * 1e-6 * 10
    assert np.isclose(FT.lr_at(500 + 4750, 10000, 5e-4, 500), 2.5e-4)
