"""
Test fixtures: a small but real VoxTellModel (VoxTell's own classes, smaller widths,
64^3 patches) inside a real VoxTellPredictor, and synthetic CT cases in the HaN-Seg
layout with spheres painted into the CT where the OAR masks are.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import ft_config as C  # noqa: E402
import ft_prompts as FP  # noqa: E402

PATCH = 64
EMB_DIM = 32
ORGAN_HU = 400.0


def _decoder_configs(features, patch=PATCH):
    return {k: {"channels": features[k], "shape": (patch // 2 ** k,) * 3} for k in range(6)}


def tiny_model(seed=0):
    import torch
    from torch import nn
    from voxtell.model.voxtell_model import VoxTellModel
    features = [8, 16, 16, 16, 16, 16]
    old = VoxTellModel.DECODER_CONFIGS
    VoxTellModel.DECODER_CONFIGS = _decoder_configs(features)
    try:
        torch.manual_seed(seed)
        m = VoxTellModel(
            input_channels=1, n_stages=6, features_per_stage=features, conv_op=nn.Conv3d,
            kernel_sizes=[[3, 3, 3]] * 6, strides=[[1, 1, 1]] + [[2, 2, 2]] * 5,
            n_blocks_per_stage=[1] * 6, n_conv_per_stage_decoder=[1] * 5, conv_bias=True,
            norm_op=nn.InstanceNorm3d, norm_op_kwargs={"eps": 1e-5, "affine": True},
            nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True}, deep_supervision=False,
            decoder_layer=4, text_embedding_dim=EMB_DIM, num_maskformer_stages=5, num_heads=2,
            query_dim=64, project_to_decoder_hidden_dim=64)
    finally:
        VoxTellModel.DECODER_CONFIGS = old
    m.eval()
    return m


def text_vec(text):
    h = int(hashlib.sha256(text.lower().encode()).hexdigest()[:8], 16)
    return np.random.default_rng(h).normal(size=EMB_DIM).astype(np.float16)


def all_texts(structures):
    texts = set(C.all_negatives())
    for code in C.LANGUAGE_FILES:
        _, table = FP.load_language(code)
        for s in structures:
            texts |= set(table.get(s, {}).values())
    texts |= set(structures)
    return texts


def tiny_predictor(structures=C.OARS_HN, seed=0):
    import torch
    from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization
    from voxtell.inference.predictor import VoxTellPredictor
    p = object.__new__(VoxTellPredictor)
    p.device = torch.device("cpu")
    p.normalization = ZScoreNormalization(intensityproperties={})
    p.tile_step_size = 0.5
    p.perform_everything_on_device = False
    p._text_encoding_model = None
    p.tokenizer = None
    p.text_backbone = None
    p.max_text_length = 8192
    p.embedding_bank = {t.lower(): text_vec(t) for t in all_texts(structures)}
    p.patch_size = [PATCH] * 3
    p.network = tiny_model(seed)
    return p


# ----------------------------------------------------------------------------- synthetic data

LAYOUT = {  # structure -> (centre in mm, LPS, relative to the image centre; radius mm)
    "Parotid_L": ((22.0, 0.0, 0.0), 7.0),       # LPS +x = patient left
    "Parotid_R": ((-22.0, 0.0, 0.0), 7.0),
    "Brainstem": ((0.0, 8.0, 18.0), 6.0),
    "SpinalCord": ((0.0, 14.0, -15.0), 4.0),
    "Cochlea_L": ((16.0, -6.0, 20.0), 2.5),
    "Bone_Mandible": ((0.0, -20.0, -8.0), 8.0),
}


def make_case(root, case, size=(80, 72, 40), spacing=(1.0, 1.0, 2.5), flip=False, missing=(),
              empty=(), seed=0):
    """CT .nrrd + OAR .seg.nrrd files. flip: axes stored right-to-left / posterior-to-anterior
    (direction -1), so VoxTell's reorientation is exercised."""
    rng = np.random.default_rng(seed)
    d = Path(root) / case
    d.mkdir(parents=True, exist_ok=True)
    sx, sy, sz = size
    arr = rng.normal(0, 20, (sz, sy, sx)).astype(np.float32)        # (z, y, x) soft tissue around 0 HU
    arr[:, :, :4] = -1000                                            # some air
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)
    direction = (-1, 0, 0, 0, -1, 0, 0, 0, 1) if flip else (1, 0, 0, 0, 1, 0, 0, 0, 1)
    img.SetDirection(direction)
    centre_idx = np.array(size, float) / 2
    origin = -np.array(direction).reshape(3, 3) @ (centre_idx * np.array(spacing))
    img.SetOrigin(tuple(origin))
    # physical coordinates of every voxel
    zz, yy, xx = np.meshgrid(np.arange(sz), np.arange(sy), np.arange(sx), indexing="ij")
    idx = np.stack([xx, yy, zz], -1).reshape(-1, 3).astype(float)
    D = np.array(direction, float).reshape(3, 3)
    phys = (idx * np.array(spacing)) @ D.T + origin
    phys = phys.reshape(sz, sy, sx, 3)
    for s, (c, r) in LAYOUT.items():
        m = np.linalg.norm(phys - np.array(c), axis=-1) <= r
        arr[m] = ORGAN_HU
        if s in missing:
            continue
        mi = sitk.GetImageFromArray((m & (s not in empty)).astype(np.uint8))
        mi.CopyInformation(img)
        sitk.WriteImage(mi, str(d / C.GT_PATTERN.format(case=case, structure=s)), useCompression=True)
    ct = sitk.GetImageFromArray(arr.astype(np.int16))
    ct.CopyInformation(img)
    sitk.WriteImage(ct, str(d / C.CT_PATTERN.format(case=case)), useCompression=True)
    return d


@pytest.fixture
def cohort(tmp_path):
    root = tmp_path / "data"
    for i in range(10):
        make_case(root, f"case_{101 + i}", flip=(i % 3 == 1), seed=i,
                  missing=("Cochlea_L",) if i % 4 == 0 else (), empty=("Bone_Mandible",) if i == 2 else ())
    return root


@pytest.fixture
def predictor_factory(monkeypatch):
    import ft_common as FC
    made = []

    def factory(*a, **k):
        p = tiny_predictor()
        made.append(p)
        return p
    monkeypatch.setattr(FC, "make_predictor", factory)
    return made
