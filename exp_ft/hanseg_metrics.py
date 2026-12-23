#!/usr/bin/env python3
"""
hanseg_metrics.py -- segmentation metrics for the VoxTell HaN-Seg experiments.

Every function works on boolean numpy arrays in (z, y, x) order, with the voxel
spacing given in mm as (sz, sy, sx). Axis 0 is treated as the axial (slice)
axis, so orient images consistently first (e.g. sitk.DICOMOrient(img, "LPS")
for both prediction and GT) and put both on the same grid.

Overlap / volume
    dice(pred, gt)
    volume_ml(mask, spacing)

Surface (Nikolov et al. 2018, boundary-voxel version)
    surface_distances(pred, gt, spacing)        directed distances, both ways
    nsd(pred, gt, spacing, taus)                Normalized Surface Dice per tau
    hd95(pred, gt, spacing)                     95th-percentile Hausdorff distance
    assd(pred, gt, spacing)                     average symmetric surface distance

Clinical editing effort (Vaassen et al. 2020)
    added_path_length(pred, gt, spacing, taus)  APL in mm, slice-wise on axial slices

Ensembles and prompt uncertainty (for experiments with several prompts)
    majority_vote(masks)                        ensemble mask + vote fraction p
    prompt_uncertainty(masks)                   U, disagree, empty_frac, combined

One call for everything
    evaluate(pred, gt, spacing, ...)            -> (scores dict, details dict)
        details holds the cropped boundary / distance / APL maps that
        hanseg_viz.py draws, so nothing is computed twice.

Conventions
    - Empty GT: metrics are undefined; evaluate() raises ValueError.
    - Empty prediction with non-empty GT: Dice 0, NSD 0, HD95/ASSD NaN
      (infinite distance), APL = whole GT contour.
    - NSD and HD95 use boundary VOXELS (not a mesh surface); say so in the paper.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy import ndimage as ndi

_ST3 = ndi.generate_binary_structure(3, 1)      # 6-connectivity for 3D boundaries
_ST2 = ndi.generate_binary_structure(2, 1)      # 4-connectivity for 2D contours


# =============================================================================
# Helpers
# =============================================================================

def crop_box(masks, margin_vox=2, shape=None):
    """Bounding box (tuple of slices) of the union of the masks plus a margin.
    Returns None if all masks are empty."""
    any_m = None
    for m in masks:
        if m is not None and m.any():
            any_m = m.copy() if any_m is None else (any_m | m)
    if any_m is None:
        return None
    shape = shape or any_m.shape
    idx = np.argwhere(any_m)
    margin = np.broadcast_to(np.asarray(margin_vox, int), (3,))
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def boundary_3d(mask):
    """Boundary voxels: inside voxels with at least one 6-neighbour outside."""
    return mask & ~ndi.binary_erosion(mask, structure=_ST3, border_value=0)


def boundary_2d(mask):
    """Contour pixels of a 2D mask: inside pixels with a 4-neighbour outside."""
    return mask & ~ndi.binary_erosion(mask, structure=_ST2, border_value=0)


# =============================================================================
# Overlap and volume
# =============================================================================

def crop_to_gt_slices(mask, gt, axis=0):
    """Zero `mask` outside the slices (along `axis`, cranio-caudal for axial CT arrays) that contain ground truth.
    For structures contoured only near the target (e.g. sigmoid or bowel), only that part is scored; prediction
    and ground truth are then compared on the same slices. An empty ground truth leaves the mask unchanged."""
    other = tuple(i for i in range(gt.ndim) if i != axis)
    zs = np.flatnonzero(gt.any(axis=other))
    if not len(zs):
        return mask
    out = mask.copy()
    index = [slice(None)] * mask.ndim
    index[axis] = slice(0, int(zs[0]))
    out[tuple(index)] = False
    index[axis] = slice(int(zs[-1]) + 1, None)
    out[tuple(index)] = False
    return out


def dice(pred, gt):
    s = int(pred.sum()) + int(gt.sum())
    return float(2 * np.logical_and(pred, gt).sum() / s) if s else float("nan")


def volume_ml(mask, spacing):
    return float(mask.sum() * np.prod(spacing) / 1000.0)


# =============================================================================
# Surface metrics
# =============================================================================

def surface_distances(pred, gt, spacing):
    """Directed boundary distances in mm. Both masks must be non-empty.

    Returns d_pg (each pred boundary voxel -> nearest GT boundary voxel),
            d_gp (each GT boundary voxel -> nearest pred boundary voxel),
            bp, bg (boundary masks, same shape as the inputs).
    """
    bp, bg = boundary_3d(pred), boundary_3d(gt)
    dt_g = ndi.distance_transform_edt(~bg, sampling=spacing)
    dt_p = ndi.distance_transform_edt(~bp, sampling=spacing)
    return dt_g[bp], dt_p[bg], bp, bg


def nsd_from_distances(d_pg, d_gp, taus):
    n = len(d_pg) + len(d_gp)
    if n == 0:
        return {t: float("nan") for t in taus}
    return {t: float(((d_pg <= t).sum() + (d_gp <= t).sum()) / n) for t in taus}


def nsd(pred, gt, spacing, taus=(1.0, 2.0, 3.0)):
    if not gt.any():
        raise ValueError("NSD undefined for empty GT")
    if not pred.any():
        return {t: 0.0 for t in taus}
    d_pg, d_gp, _, _ = surface_distances(pred, gt, spacing)
    return nsd_from_distances(d_pg, d_gp, taus)


def hd95_from_distances(d_pg, d_gp):
    if len(d_pg) == 0 or len(d_gp) == 0:
        return float("nan")
    return float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95)))


def hd95(pred, gt, spacing):
    if not (pred.any() and gt.any()):
        return float("nan")
    d_pg, d_gp, _, _ = surface_distances(pred, gt, spacing)
    return hd95_from_distances(d_pg, d_gp)


def assd_from_distances(d_pg, d_gp):
    n = len(d_pg) + len(d_gp)
    if len(d_pg) == 0 or len(d_gp) == 0:
        return float("nan")
    return float((d_pg.sum() + d_gp.sum()) / n)


def assd(pred, gt, spacing):
    if not (pred.any() and gt.any()):
        return float("nan")
    d_pg, d_gp, _, _ = surface_distances(pred, gt, spacing)
    return assd_from_distances(d_pg, d_gp)


# =============================================================================
# Added path length (Vaassen et al. 2020)
# =============================================================================

def added_path_length(pred, gt, spacing, taus=(1.0,)):
    """Slice-wise added path length on axial slices (axis 0).

    For every axial slice with GT: GT contour pixels farther than tau (mm,
    in-plane) from the predicted contour have to be drawn. Slices with a
    prediction but no GT cost nothing (deleting is not drawing).
    Path length = number of contour pixels x mean in-plane pixel size.

    Returns dict:
        apl_mm        {tau: added path length, mm}
        gt_path_mm    total GT contour length, mm
        per_slice_mm  {tau: array (n_slices,) of added length per slice}
        gt_contour, pred_contour, added   boolean 3D maps (added = first tau)
        n_gt_slices, n_pred_only_slices
    """
    sy, sx = float(spacing[1]), float(spacing[2])
    px = (sy + sx) / 2.0
    nz = gt.shape[0]
    per = {t: np.zeros(nz) for t in taus}
    gt_c = np.zeros_like(gt)
    pr_c = np.zeros_like(gt)
    added = np.zeros_like(gt)
    gt_len = 0.0
    gt_slices = np.flatnonzero(gt.any(axis=(1, 2)))
    pred_slices = np.flatnonzero(pred.any(axis=(1, 2)))
    for z in pred_slices:
        pr_c[z] = boundary_2d(pred[z])
    for z in gt_slices:
        g = boundary_2d(gt[z])
        gt_c[z] = g
        gt_len += g.sum() * px
        if not pred[z].any():
            for t in taus:
                per[t][z] = g.sum() * px
            added[z] = g
            continue
        dt = ndi.distance_transform_edt(~pr_c[z], sampling=(sy, sx))
        for i, t in enumerate(taus):
            a = g & (dt > t)
            per[t][z] = a.sum() * px
            if i == 0:
                added[z] = a
    return {
        "apl_mm": {t: float(per[t].sum()) for t in taus},
        "gt_path_mm": float(gt_len),
        "per_slice_mm": per,
        "gt_contour": gt_c,
        "pred_contour": pr_c,
        "added": added,
        "n_gt_slices": int(len(gt_slices)),
        "n_pred_only_slices": int(len(set(pred_slices) - set(gt_slices))),
    }


# =============================================================================
# Ensembles and prompt uncertainty
# =============================================================================

def majority_vote(masks):
    """Strict per-voxel majority of the NON-EMPTY masks (ties -> background).

    Returns (ensemble mask, vote fraction p in [0, 1], number of non-empty masks).
    Empty masks abstain, so one failed prompt does not erase the structure.
    """
    masks = list(masks)
    if not masks:
        raise ValueError("no masks")
    nonempty = [m for m in masks if m.any()]
    if not nonempty:
        z = np.zeros_like(masks[0])
        return z, np.zeros(z.shape, np.float32), 0
    p = np.mean(nonempty, axis=0, dtype=np.float32)
    return p > 0.5, p, len(nonempty)


def prompt_uncertainty(masks):
    """Disagreement between prompt predictions of one structure.

        U          mean p(1-p) over the union of non-empty masks   (0 .. 0.25)
        disagree   1 - mean pairwise Dice of non-empty masks       (0 .. 1)
        empty_frac fraction of prompts that predicted nothing      (0 .. 1)
        combined   1 - (1 - empty_frac)(1 - 4U): high if many prompts abstain
                   OR the rest disagree                            (0 .. 1)
    Undefined values are NaN (e.g. disagree with < 2 non-empty masks).
    """
    masks = list(masks)
    n = len(masks)
    nonempty = [m for m in masks if m.any()]
    out = {"n_members": n, "n_nonempty": len(nonempty),
           "empty_frac": 1 - len(nonempty) / n if n else float("nan")}
    if not nonempty:
        out.update(U=float("nan"), disagree=float("nan"), combined=1.0)
        return out
    p = np.mean(nonempty, axis=0, dtype=np.float32)
    union = p > 0
    out["U"] = float((p * (1 - p))[union].mean())
    if len(nonempty) >= 2:
        pw = [dice(a, b) for a, b in itertools.combinations(nonempty, 2)]
        out["disagree"] = float(1 - np.nanmean(pw))
    else:
        out["disagree"] = float("nan")
    out["combined"] = float(1 - (1 - out["empty_frac"]) * (1 - 4 * out["U"]))
    return out


# =============================================================================
# Everything at once
# =============================================================================

METRICS = ("dice", "nsd", "hd95", "assd", "apl", "volume")


def evaluate(pred, gt, spacing, metrics=("dice", "nsd", "hd95", "apl", "volume"),
             nsd_taus=(1.0, 2.0, 3.0), apl_taus=(1.0,), keep_details=True):
    """Compute the chosen metrics for one prediction.

    pred, gt   boolean (z, y, x) arrays on the same grid
    spacing    (sz, sy, sx) in mm

    Returns (scores, details)
        scores   flat dict ready for a CSV row, e.g. dice, nsd_1mm, hd95_mm,
                 apl_1mm_cm, rel_apl_1mm, gt_path_cm, gt_ml, pred_ml, ...
        details  None or dict with
                 box          crop (slices) used for the surface / APL maps
                 bp, bg       3D boundary maps (cropped)
                 d_bp, d_bg   3D maps (cropped): distance of each boundary voxel
                              to the other surface (NaN elsewhere)
                 apl          output of added_path_length on the crop
                 apl_per_slice_full  per-slice APL (first tau) on the FULL z range
    """
    if not gt.any():
        raise ValueError("GT is empty")
    metrics = set(metrics)
    unknown = metrics - set(METRICS)
    if unknown:
        raise ValueError(f"unknown metrics {sorted(unknown)}; valid: {METRICS}")
    pred = pred.astype(bool, copy=False)
    gt = gt.astype(bool, copy=False)
    spacing = tuple(float(s) for s in spacing)

    sc = {"pred_empty": int(not pred.any())}
    det = {} if keep_details else None

    if "dice" in metrics:
        sc["dice"] = round(dice(pred, gt), 4)
    if "volume" in metrics:
        g, p = volume_ml(gt, spacing), volume_ml(pred, spacing)
        sc.update(gt_ml=round(g, 3), pred_ml=round(p, 3),
                  vol_ratio=round(p / g, 4) if g else float("nan"))

    need_surface = metrics & {"nsd", "hd95", "assd"}
    need_apl = "apl" in metrics
    if not (need_surface or need_apl):
        return sc, det

    taus_all = list(nsd_taus) + list(apl_taus)
    margin = int(np.ceil(max(taus_all) / min(spacing))) + 2 if taus_all else 2
    box = crop_box([gt, pred], margin)
    pc, gc = pred[box], gt[box]
    if det is not None:
        det["box"] = box

    if need_surface:
        if pc.any():
            d_pg, d_gp, bp, bg = surface_distances(pc, gc, spacing)
        else:
            bp = np.zeros_like(pc)
            bg = boundary_3d(gc)
            d_pg = np.array([])
            d_gp = np.full(int(bg.sum()), np.inf)
        if "nsd" in metrics:
            vals = nsd_from_distances(d_pg, d_gp, nsd_taus) if pc.any() \
                else {t: 0.0 for t in nsd_taus}
            for t in nsd_taus:
                sc[f"nsd_{t:g}mm"] = round(vals[t], 4)
        if "hd95" in metrics:
            sc["hd95_mm"] = round(hd95_from_distances(d_pg, d_gp), 2) if pc.any() else float("nan")
        if "assd" in metrics:
            sc["assd_mm"] = round(assd_from_distances(d_pg, d_gp), 2) if pc.any() else float("nan")
        if det is not None:
            d_bp = np.full(pc.shape, np.nan, np.float32)
            d_bg = np.full(pc.shape, np.nan, np.float32)
            d_bp[bp] = d_pg
            d_bg[bg] = d_gp
            det.update(bp=bp, bg=bg, d_bp=d_bp, d_bg=d_bg)

    if need_apl:
        a = added_path_length(pc, gc, spacing, apl_taus)
        sc["gt_path_cm"] = round(a["gt_path_mm"] / 10, 2)
        for t in apl_taus:
            sc[f"apl_{t:g}mm_cm"] = round(a["apl_mm"][t] / 10, 2)
            sc[f"rel_apl_{t:g}mm"] = round(a["apl_mm"][t] / a["gt_path_mm"], 4) \
                if a["gt_path_mm"] else float("nan")
        sc["gt_slices"] = a["n_gt_slices"]
        sc["pred_only_slices"] = a["n_pred_only_slices"]
        if det is not None:
            det["apl"] = a
            full = np.zeros(gt.shape[0])
            full[box[0]] = a["per_slice_mm"][apl_taus[0]]
            det["apl_per_slice_full"] = full
    return sc, det


# =============================================================================
# Self-test:  python hanseg_metrics.py
# =============================================================================

def _selftest():
    sp = (2.0, 1.0, 1.0)
    z, y, x = np.ogrid[:30, :60, :60]
    ball = ((z - 15) * 2.0) ** 2 + (y - 30) ** 2 + (x - 30) ** 2 <= 12 ** 2
    shifted = np.roll(ball, 2, axis=2)                    # 2 mm shift in x
    s, _ = evaluate(ball, ball, sp, metrics=METRICS)
    assert s["dice"] == 1 and s["nsd_1mm"] == 1 and s["hd95_mm"] == 0 and s["apl_1mm_cm"] == 0
    s, d = evaluate(shifted, ball, sp, metrics=METRICS)
    assert 0.8 < s["dice"] < 1 and s["nsd_3mm"] == 1 and s["nsd_1mm"] < 1
    assert 1.5 <= s["hd95_mm"] <= 2.5, s
    assert 0 < s["rel_apl_1mm"] < 1
    s, _ = evaluate(np.zeros_like(ball), ball, sp, metrics=METRICS)
    assert s["dice"] == 0 and s["nsd_1mm"] == 0 and np.isnan(s["hd95_mm"]) and s["rel_apl_1mm"] == 1
    ens, p, n = majority_vote([ball, shifted, np.roll(ball, -2, axis=2), np.zeros_like(ball)])
    assert n == 3 and dice(ens, ball) > 0.9
    u = prompt_uncertainty([ball, shifted, np.zeros_like(ball)])
    assert abs(u["empty_frac"] - 1 / 3) < 1e-9 and 0 < u["U"] < 0.25
    print("hanseg_metrics self-test passed")


if __name__ == "__main__":
    _selftest()
