"""
ft_data.py -- cases, cross-validation splits, the preprocessing cache and the
patch sampler (with augmentation) for fine-tuning VoxTell.

Geometry
--------
Training uses exactly the input VoxTell sees at inference in the benchmark
(native voxel grid, no resampling):
  CT .nrrd -> .nii -> VoxTell's reader (nnU-Net NibabelIOWithReorient, RAS, (z, y, x))
  -> crop_to_nonzero -> z-score over the cropped volume.
GT masks are put on the CT grid (nearest neighbour, exact for the converted TUM data
and for HaN-Seg's cropped .seg.nrrd files) and read with the same reader, so image
and masks share one array grid.

To keep the cache small, only a region around the contoured OARs is stored: their
union bounding box widened by one patch (192 voxels) per side. Any 192^3 window that
touches an OAR therefore lies completely inside stored data. The z-score statistics
are computed on the whole cropped volume first (as VoxTell does), then the region is
cut out.

Labels
------
  present  GT file with voxels    -> positive where the patch contains it, empty target elsewhere
  absent   GT file, empty mask    -> not used (an empty contour in clinical data is unreliable)
  unknown  no GT file             -> never used (not contoured != not there)
Negative prompts are organs that are never inside a head-and-neck CT (ft_config).
"""

import json
import math
import random
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
import SimpleITK as sitk

import ft_config as C

CACHE_VERSION = 2


# =============================================================================
# cases and splits
# =============================================================================

def find_case_dir(root, case):
    root = Path(root)
    for d in (root / case, root / "set_1" / case):
        if d.is_dir():
            return d
    return None


def discover_cases(data, ct_pattern=C.CT_PATTERN):
    """-> {case: CT path} for every sub-folder of `data` that holds a CT."""
    data = Path(data)
    if not data.is_dir():
        raise FileNotFoundError(f"data folder not found: {data}")
    out = {}
    for d in sorted(data.iterdir()):
        if d.is_dir():
            ct = d / ct_pattern.format(case=d.name)
            if ct.exists():
                out[d.name] = ct
    return out


def gt_path(data, case, structure, gt_pattern=C.GT_PATTERN):
    d = find_case_dir(data, case)
    if d is None:
        return None
    p = d / gt_pattern.format(case=case, structure=structure)
    return p if p.exists() else None


def cases_with_gt(data, cases, structures, gt_pattern=C.GT_PATTERN):
    """Cases that have at least one GT file among `structures`."""
    return [c for c in cases if any(gt_path(data, c, s, gt_pattern) for s in structures)]


def make_folds(cases, n_folds, split_seed):
    """Patient-level folds: sorted cases, shuffled with split_seed, dealt round-robin.
    Deterministic and independent of any training seed."""
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    if len(cases) < n_folds:
        raise ValueError(f"{len(cases)} cases cannot make {n_folds} folds")
    pool = sorted(cases)
    random.Random(split_seed).shuffle(pool)
    return [sorted(pool[i::n_folds]) for i in range(n_folds)]


def make_split(cases, fold, n_folds=C.SPLIT["n_folds"], split_seed=C.SPLIT["split_seed"],
               val_frac=C.SPLIT["val_frac"], min_val=C.SPLIT["min_val"], n_train=0, subset_seed=0):
    """-> dict(train, val, test, folds). Inner validation = val_frac of the training
    pool (at least min_val). n_train > 0 keeps a random subset of the training pool
    (learning curve); validation and test are unchanged by it."""
    folds = make_folds(cases, n_folds, split_seed)
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in 0..{n_folds - 1}")
    test = folds[fold]
    rest = sorted(set(cases) - set(test))
    r = rest[:]
    random.Random(split_seed * 1000 + fold + 1).shuffle(r)
    n_val = max(min_val, int(round(val_frac * len(rest))))
    n_val = min(n_val, max(0, len(rest) - 1))
    val = sorted(r[:n_val])
    train = sorted(r[n_val:])
    if n_train:
        if n_train > len(train):
            raise ValueError(f"n_train {n_train} > training pool {len(train)}")
        t = train[:]
        random.Random(subset_seed * 7919 + fold).shuffle(t)
        train = sorted(t[:n_train])
    assert not (set(train) & set(val)) and not (set(train) & set(test)) and not (set(val) & set(test))
    return dict(train=train, val=val, test=sorted(test), folds=folds)


# =============================================================================
# preprocessing (identical to VoxTellPredictor.preprocess)
# =============================================================================

def reader():
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
    return NibabelIOWithReorient()


def to_reference(img, ref, interp, default):
    r = sitk.ResampleImageFilter()
    r.SetReferenceImage(ref)
    r.SetInterpolator(interp)
    r.SetDefaultPixelValue(default)
    return r.Execute(img)


def read_ct_as_voxtell(ct_path, tmp):
    """CT file -> (sitk image, data (1, z, y, x) float32 as VoxTell's reader gives it, props).
    The benchmark writes the CT to NIfTI with SimpleITK and lets VoxTell read it; same here."""
    ct = sitk.ReadImage(str(ct_path))
    nii = Path(tmp) / "ct.nii"
    sitk.WriteImage(ct, str(nii))
    data, props = reader().read_images([str(nii)])
    nii.unlink()
    return ct, data, props


def voxtell_preprocess(data):
    """Exactly VoxTellPredictor.preprocess: float32 copy, crop_to_nonzero, z-score.
    -> (normalised (1, z, y, x) float32, bbox, original shape)."""
    from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
    from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization
    if data.ndim == 3:
        data = data[None]
    data = data.astype(np.float32)
    orig_shape = data.shape[1:]
    data, _, bbox = crop_to_nonzero(data, None)
    data = ZScoreNormalization(intensityproperties={}).run(data, None)
    return data, bbox, orig_shape


def read_mask_on_ct_grid(gt_file, ct, tmp, name="m"):
    """GT file -> bool array (z, y, x) on VoxTell's array grid of `ct` (full, uncropped)."""
    g = sitk.ReadImage(str(gt_file))
    g = sitk.Cast(g > 0, sitk.sitkUInt8)
    g = to_reference(g, ct, sitk.sitkNearestNeighbor, 0)
    p = Path(tmp) / f"{name}.nii"
    sitk.WriteImage(g, str(p))
    seg, _ = reader().read_seg(str(p))
    p.unlink()
    return seg[0] > 0


def _region(bboxes, shape, margin):
    lo = np.min([b[0] for b in bboxes], 0) - margin
    hi = np.max([b[1] for b in bboxes], 0) + margin
    lo = np.clip(lo, 0, None)
    hi = np.minimum(hi, shape)
    return lo.astype(int), hi.astype(int)


def preprocess_case(case, ct_path, data_root, structures, cdir, gt_pattern=C.GT_PATTERN,
                    margin=192, force=False):
    """Write <case>_img.npy (float16, z-scored, region only) and <case>_masks.npz.
    Returns the meta dict (also <case>_meta.json). Reused when nothing changed."""
    cdir = Path(cdir)
    cdir.mkdir(parents=True, exist_ok=True)
    meta_p = cdir / f"{case}_meta.json"
    gts = {s: gt_path(data_root, case, s, gt_pattern) for s in structures}
    stamp = dict(ct_mtime=Path(ct_path).stat().st_mtime,
                 gt_mtime={s: (p.stat().st_mtime if p else None) for s, p in gts.items()})
    if meta_p.exists() and not force:
        m = json.loads(meta_p.read_text())
        if (m.get("version") == CACHE_VERSION and m.get("structures_requested") == sorted(structures)
                and m.get("stamp") == json.loads(json.dumps(stamp)) and m.get("margin") == margin
                and (cdir / f"{case}_img.npy").exists() and (cdir / f"{case}_masks.npz").exists()):
            return m
    with tempfile.TemporaryDirectory() as tmp:
        ct, data, props = read_ct_as_voxtell(ct_path, tmp)
        norm, bbox, orig_shape = voxtell_preprocess(data)
        img = norm[0]
        crop = tuple(slice(int(a), int(b)) for a, b in bbox)
        masks, present, absent, unknown = {}, [], [], []
        for s in structures:
            if gts[s] is None:
                unknown.append(s)
                continue
            m = read_mask_on_ct_grid(gts[s], ct, tmp, s)
            if m.shape != tuple(orig_shape):
                raise RuntimeError(f"{case} {s}: mask grid {m.shape} != CT grid {orig_shape}")
            m = m[crop]
            if not m.any():
                absent.append(s)
                continue
            masks[s] = m
            present.append(s)
    shape = np.array(img.shape)
    if present:
        bbs = []
        for m in masks.values():
            idx = np.argwhere(m)
            bbs.append((idx.min(0), idx.max(0) + 1))
        rlo, rhi = _region(bbs, shape, margin)
    else:
        rlo, rhi = np.zeros(3, int), shape.astype(int)
    rsl = tuple(slice(int(a), int(b)) for a, b in zip(rlo, rhi))
    np.save(cdir / f"{case}_img.npy", img[rsl].astype(np.float16))
    rng = np.random.default_rng(zlib.crc32(case.encode()))        # reproducible
    arrays = {}
    for s, m in masks.items():
        m = m[rsl]
        idx = np.argwhere(m)
        lo, hi = idx.min(0), idx.max(0) + 1
        fg = idx[rng.choice(len(idx), size=min(len(idx), 10000), replace=False)].astype(np.int32)
        arrays[f"{s}__bbox"] = np.stack([lo, hi], 1).astype(np.int32)       # (3, 2), region coordinates
        arrays[f"{s}__mask"] = m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        arrays[f"{s}__fg"] = fg
    np.savez_compressed(cdir / f"{case}_masks.npz", **arrays)
    meta = dict(version=CACHE_VERSION, case=case, ct=str(ct_path), stamp=stamp, margin=margin,
                spacing_zyx=[float(v) for v in props["spacing"]], orig_shape_zyx=[int(v) for v in orig_shape],
                crop_bbox=[[int(a), int(b)] for a, b in bbox], cropped_shape_zyx=[int(v) for v in shape],
                region_lo=[int(v) for v in rlo], region_hi=[int(v) for v in rhi],
                present=present, absent=absent, unknown=unknown, structures_requested=sorted(structures))
    meta_p.write_text(json.dumps(meta, indent=1))
    return meta


def preprocess_all(cases, ct_paths, data_root, structures, cdir, log=print, errlog=None, **kw):
    metas = {}
    for i, c in enumerate(cases, 1):
        t0 = time.time()
        try:
            metas[c] = preprocess_case(c, ct_paths[c], data_root, structures, cdir, **kw)
            m = metas[c]
            log(f"cache {c} [{i}/{len(cases)}]: {len(m['present'])} OARs, region "
                f"{[b - a for a, b in zip(m['region_lo'], m['region_hi'])]} of {m['cropped_shape_zyx']} "
                f"({time.time() - t0:.0f}s)")
        except Exception as e:  # noqa: BLE001
            if errlog is None:
                raise
            errlog.add(c, "", "", "preprocess", e)
    return metas


# =============================================================================
# patch sampling
# =============================================================================

class CaseData:
    def __init__(self, cdir, case, meta):
        self.case = case
        self.img = np.load(Path(cdir) / f"{case}_img.npy", mmap_mode="r")
        z = np.load(Path(cdir) / f"{case}_masks.npz")
        self.masks = {s: (z[f"{s}__bbox"], z[f"{s}__mask"], z[f"{s}__fg"]) for s in meta["present"]}
        self.present = list(meta["present"])
        self.spacing = np.array(meta["spacing_zyx"], float)


def _copy(dst, src, start):
    """Copy the part of src inside the window [start, start + dst.shape) into dst."""
    P = dst.shape
    s_src, s_dst = [], []
    for ax in range(3):
        a, b = max(start[ax], 0), min(start[ax] + P[ax], src.shape[ax])
        if b <= a:
            return
        s_src.append(slice(a, b))
        s_dst.append(slice(a - start[ax], b - start[ax]))
    dst[tuple(s_dst)] = src[tuple(s_src)]


def _start(center, size, patch, rng, fg):
    """Window start along one axis. fg: the window contains `center` at a random position."""
    if size >= patch:
        s = center - int(rng.integers(0, patch)) if fg else int(rng.integers(0, size - patch + 1))
        return int(np.clip(s, 0, size - patch))
    return (size - patch) // 2                      # volume smaller than the patch: centre it


def rotation_matrix(angles):
    """Rotation about the z, y and x axes (radians), in (z, y, x) coordinates."""
    az, ay, ax = angles
    cz, sz, cy, sy, cx, sx = math.cos(az), math.sin(az), math.cos(ay), math.sin(ay), math.cos(ax), math.sin(ax)
    Rz = np.array([[1, 0, 0], [0, cz, -sz], [0, sz, cz]])          # rotates the (y, x) plane
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])          # rotates the (z, x) plane
    Rx = np.array([[cx, -sx, 0], [sx, cx, 0], [0, 0, 1]])          # rotates the (z, y) plane
    return Rz @ Ry @ Rx


def voxel_affine(spacing, angles, scale):
    """Matrix A mapping an output voxel offset to an input voxel offset, for a rotation
    and an isotropic zoom done in PHYSICAL space (anisotropic voxels stay correct).
    scale > 1 enlarges the anatomy (zoom in)."""
    sp = np.asarray(spacing, float)
    R = rotation_matrix(angles)
    return np.diag(1.0 / sp) @ R @ np.diag(sp) / float(scale)


class PatchSampler:
    """Draws training / validation patches.

    prompts      {language: {structure: [texts]}}   training prompts
    negatives    {language: [texts]}                outside-FOV negative prompts
    prompt_index {lowercase text: row of the embedding table}
    """

    def __init__(self, cdir, metas, cases, prompts, negatives, prompt_index, patch=(192, 192, 192),
                 n_pos=2, n_neg=1, fg_prob=0.85, aug=None):
        self.cdir, self.metas = Path(cdir), metas
        self.cases = [c for c in cases if c in metas and metas[c]["present"]]
        if not self.cases:
            raise ValueError("no case with a contoured OAR to sample from")
        self.prompts, self.negatives = prompts, negatives
        self.languages = sorted(prompts)
        self.prompt_index = prompt_index
        self.patch = tuple(int(p) for p in patch)
        self.n_pos, self.n_neg, self.fg_prob = int(n_pos), int(n_neg), float(fg_prob)
        self.aug = aug
        self.data = {}
        for lang, table in prompts.items():
            for texts in table.values():
                for t in texts:
                    if t.lower() not in prompt_index:
                        raise KeyError(f"no embedding for prompt {t!r}")
        for lang, texts in negatives.items():
            for t in texts:
                if t.lower() not in prompt_index:
                    raise KeyError(f"no embedding for negative prompt {t!r}")

    def case_data(self, c):
        if c not in self.data:
            self.data[c] = CaseData(self.cdir, c, self.metas[c])
        return self.data[c]

    # ---------------------------------------------------------------- what to sample
    def _overlaps(self, cd, start):
        """Structures with GT voxels inside the window [start, start + P)."""
        P = self.patch
        out = []
        for s, (bbox, crop, _) in cd.masks.items():
            lo = [max(start[a], int(bbox[a, 0])) for a in range(3)]
            hi = [min(start[a] + P[a], int(bbox[a, 1])) for a in range(3)]
            if any(h <= l for l, h in zip(lo, hi)):
                continue
            sub = crop[tuple(slice(l - int(bbox[a, 0]), h - int(bbox[a, 0]))
                             for a, (l, h) in enumerate(zip(lo, hi)))]
            if sub.any():
                out.append(s)
        return out

    def _text(self, structure, rng):
        langs = [l for l in self.languages if structure in self.prompts[l]]
        lang = langs[int(rng.integers(len(langs)))]
        texts = self.prompts[lang][structure]
        return lang, texts[int(rng.integers(len(texts)))]

    def _negative(self, rng):
        langs = sorted(self.negatives)
        lang = langs[int(rng.integers(len(langs)))]
        texts = self.negatives[lang]
        return lang, texts[int(rng.integers(len(texts)))]

    def sample_spec(self, rng, augment=False):
        """Choose case, window and prompts (no pixel work)."""
        P = self.patch
        case = self.cases[int(rng.integers(len(self.cases)))]
        cd = self.case_data(case)
        shape = cd.img.shape
        target = None
        if rng.random() < self.fg_prob:
            target = cd.present[int(rng.integers(len(cd.present)))]   # uniform over OARs: small ones too
            bbox, _, fg = cd.masks[target]
            vox = fg[int(rng.integers(len(fg)))] + bbox[:, 0]
            start = [_start(int(vox[a]), shape[a], P[a], rng, True) for a in range(3)]
        else:
            start = [_start(0, shape[a], P[a], rng, False) for a in range(3)]

        inside = self._overlaps(cd, start)
        pos = []
        if target is not None and target in inside:
            pos.append(target)
        others = [s for s in inside if s not in pos]
        rng.shuffle(others)
        pos += others[:max(0, self.n_pos - len(pos))]
        # fewer OARs in the window than n_pos: contoured OARs outside it (empty target, a true label)
        outside = [s for s in cd.present if s not in inside]
        rng.shuffle(outside)
        fill = outside[:max(0, self.n_pos - len(pos))]
        items = [("oar", s) for s in pos + fill]
        while len(items) < self.n_pos + self.n_neg:
            items.append(("neg", None))
        items = [items[i] for i in rng.permutation(len(items))]

        structures, prompts, languages, kinds = [], [], [], []
        for kind, s in items:
            if kind == "oar":
                lang, text = self._text(s, rng)
            else:
                lang, text = self._negative(rng)
                s = f"NEG:{text}"
            structures.append(s)
            prompts.append(text)
            languages.append(lang)
            kinds.append(kind)

        spec = dict(case=case, start=[int(v) for v in start], structures=structures, prompts=prompts,
                    languages=languages, kinds=kinds, angles=None, scale=1.0)
        if augment and self.aug:
            a = self.aug
            if rng.random() < a["p_rotation"]:
                deg = a["rotation_deg"]
                deg = list(deg) if isinstance(deg, (list, tuple)) else [deg] * 3
                spec["angles"] = [float(rng.uniform(-math.radians(d), math.radians(d))) for d in deg]
            if rng.random() < a["p_scaling"]:
                spec["scale"] = float(rng.uniform(*a["scaling"]))
        return spec

    # ---------------------------------------------------------------- pixels
    def render(self, spec, rng=None, augment=False):
        """spec -> (img (1, P, P, P) float32, idx (n,) int64, tgt (n, P, P, P) uint8)."""
        P = self.patch
        cd = self.case_data(spec["case"])
        start = spec["start"]
        n = len(spec["structures"])
        tgt = np.zeros((n, *P), np.uint8)
        spatial = spec.get("angles") is not None or abs(spec.get("scale", 1.0) - 1.0) > 1e-9
        if not spatial:
            img = np.zeros(P, np.float32)
            _copy(img, cd.img, start)
            for k, (kind, s) in enumerate(zip(spec["kinds"], spec["structures"])):
                if kind == "oar":
                    bbox, crop, _ = cd.masks[s]
                    _copy(tgt[k], crop.astype(np.uint8), [start[a] - int(bbox[a, 0]) for a in range(3)])
        else:
            img, tgt = self._render_spatial(cd, spec, tgt)
        if augment and self.aug and rng is not None:
            img = intensity_augment(img, rng, self.aug)
        idx = np.array([self.prompt_index[p.lower()] for p in spec["prompts"]], np.int64)
        return img[None].astype(np.float32, copy=False), idx, tgt

    def _render_spatial(self, cd, spec, tgt):
        import torch
        import torch.nn.functional as F
        P = np.array(self.patch)
        angles = spec.get("angles") or [0.0, 0.0, 0.0]
        A = voxel_affine(cd.spacing, angles, spec.get("scale", 1.0))
        center = np.array(spec["start"], float) + (P - 1) / 2.0
        half_out = (P - 1) / 2.0
        h = np.ceil(np.abs(A) @ half_out).astype(int) + 2               # half size of the input block
        blo = np.floor(center).astype(int) - h
        size = 2 * h + 1
        # sampling grid: output voxel o -> input position center + A o, in block coordinates
        axes = [torch.arange(p, dtype=torch.float32) - (p - 1) / 2.0 for p in P]
        oz, oy, ox = torch.meshgrid(*axes, indexing="ij")
        At = torch.from_numpy(A.T.astype(np.float32))
        off = torch.from_numpy((center - blo).astype(np.float32))
        scale = torch.from_numpy((2.0 / (size - 1)).astype(np.float32))
        grid = torch.empty((*P, 3), dtype=torch.float32)
        for k, ax in enumerate((2, 1, 0)):                               # grid_sample wants (x, y, z)
            pos = oz * At[0, ax] + oy * At[1, ax] + ox * At[2, ax] + off[ax]
            grid[..., k] = pos * scale[ax] - 1.0
        del oz, oy, ox, pos
        grid = grid[None]

        def warp(block):
            t = torch.from_numpy(block)[None, None]
            return F.grid_sample(t, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]

        block = np.zeros(size, np.float32)
        _copy(block, cd.img, list(blo))
        img = warp(block).numpy().astype(np.float32)
        del block
        for k, (kind, s) in enumerate(zip(spec["kinds"], spec["structures"])):
            if kind != "oar":
                continue
            bbox, crop, _ = cd.masks[s]
            m = np.zeros(size, np.float32)
            _copy(m, crop.astype(np.float32), [int(blo[a]) - int(bbox[a, 0]) for a in range(3)])
            if m.any():
                tgt[k] = (warp(m).numpy() >= 0.5).astype(np.uint8)
        return img, tgt

    def sample(self, rng, augment=True):
        spec = self.sample_spec(rng, augment=augment)
        img, idx, tgt = self.render(spec, rng, augment=augment)
        return img, idx, tgt, spec


# =============================================================================
# intensity augmentation (nnU-Net defaults, on z-scored data)
# =============================================================================

def intensity_augment(x, rng, a):
    import torch
    import torch.nn.functional as F
    from scipy.ndimage import gaussian_filter
    x = np.asarray(x, np.float32)
    if rng.random() < a["p_noise"]:
        x = x + rng.normal(0.0, rng.uniform(*a["noise_variance"]), x.shape).astype(np.float32)
    if rng.random() < a["p_blur"]:
        x = gaussian_filter(x, sigma=float(rng.uniform(*a["blur_sigma"]))).astype(np.float32)
    if rng.random() < a["p_brightness"]:
        x = x * np.float32(rng.uniform(*a["brightness"]))
    if rng.random() < a["p_contrast"]:
        m, lo, hi = x.mean(), x.min(), x.max()
        x = np.clip((x - m) * np.float32(rng.uniform(*a["contrast"])) + m, lo, hi).astype(np.float32)
    if rng.random() < a["p_lowres"]:
        z = float(rng.uniform(*a["lowres_scale"]))
        t = torch.from_numpy(np.ascontiguousarray(x))[None, None]
        small = [max(1, int(round(s * z))) for s in x.shape]
        t = F.interpolate(t, size=small, mode="nearest")
        x = F.interpolate(t, size=x.shape, mode="trilinear", align_corners=False)[0, 0].numpy()
    for p, invert in ((a["p_gamma_invert"], True), (a["p_gamma"], False)):
        if rng.random() < p:
            x = _gamma(x, float(rng.uniform(*a["gamma"])), invert)
    return np.ascontiguousarray(x, dtype=np.float32)


def _gamma(x, g, invert):
    if invert:
        x = -x
    m, s = x.mean(), x.std()
    lo, rng_ = x.min(), x.max() - x.min()
    y = np.power((x - lo) / (rng_ + 1e-7), g) * (rng_ + 1e-7) + lo
    y = (y - y.mean()) / (y.std() + 1e-8) * s + m          # keep mean and std
    if invert:
        y = -y
    return y.astype(np.float32)


# =============================================================================
# loader
# =============================================================================

def make_loader(sampler, batch_size, workers, seed, augment=True):
    import torch
    from torch.utils.data import DataLoader, IterableDataset

    class _DS(IterableDataset):
        def __iter__(self):
            info = torch.utils.data.get_worker_info()
            wid = info.id if info else 0
            rng = np.random.default_rng([int(seed), int(wid)])
            sampler.data = {}                         # each worker opens its own memmaps
            while True:
                img, idx, tgt, _ = sampler.sample(rng, augment=augment)
                yield torch.from_numpy(img), torch.from_numpy(idx), torch.from_numpy(tgt)

    kw = dict(batch_size=batch_size, num_workers=workers, pin_memory=torch.cuda.is_available())
    if workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(_DS(), **kw)
