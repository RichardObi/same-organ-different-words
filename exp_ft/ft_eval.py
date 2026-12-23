"""
ft_eval.py -- evaluation of zero-shot VoxTell ("zs") and the fine-tuned model ("ft")
with every prompt set, on any cohort in the HaN-Seg layout.

The prediction path is the benchmark's (exp_n2 predict_from_files), step by step:
  CT -> NIfTI -> VoxTell reader (RAS) -> VoxTellPredictor.preprocess -> sliding window
  (tile step 0.5, Gaussian weighting) -> logits > 0 -> back into the uncropped volume
  -> written with VoxTell's writer on the original CT grid -> RAS -> nearest neighbour
  onto the GT grid -> hanseg_metrics.evaluate (Dice, NSD 1/2/3 mm, HD95, APL, volume).
Zero-shot = the same network with the adapters switched off (bit-identical to VoxTell),
so "ft - zs" differences come from the adapter weights alone.

Besides the metrics, every row has `agree_ref_dice`: Dice between this prediction and
the prediction of the English prompt of the same wording (EN_C2 for C2, EN_C3 for C3,
EN_C2 for TG263) from the same model. 1 - agree_ref_dice is the label-free
cross-lingual self-check.
"""

import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import SimpleITK as sitk

import ft_common as FC
import ft_config as C
import ft_data as FD
import ft_prompts as FP
import hanseg_metrics as HM
import voxtell_lora as VL

ORIENT = "RAS"
METRICS = ("dice", "nsd", "hd95", "apl", "volume")


# =============================================================================
# sparse masks (for agreement between prompts without keeping full volumes)
# =============================================================================

class Sparse:
    """A boolean mask kept as its bounding box."""

    def __init__(self, mask):
        idx = np.argwhere(mask)
        self.shape = mask.shape
        if len(idx):
            self.lo, self.hi = idx.min(0), idx.max(0) + 1
            self.arr = mask[tuple(slice(a, b) for a, b in zip(self.lo, self.hi))].copy()
        else:
            self.lo = self.hi = None
            self.arr = None

    @property
    def n(self):
        return 0 if self.arr is None else int(self.arr.sum())


def sparse_dice(a, b):
    """Dice of two Sparse masks on the same grid; 1.0 when both are empty."""
    if a.shape != b.shape:
        raise ValueError("masks on different grids")
    if a.n == 0 and b.n == 0:
        return 1.0
    if a.n == 0 or b.n == 0:
        return 0.0
    lo = np.maximum(a.lo, b.lo)
    hi = np.minimum(a.hi, b.hi)
    inter = 0
    if np.all(hi > lo):
        sa = a.arr[tuple(slice(l - o, h - o) for l, h, o in zip(lo, hi, a.lo))]
        sb = b.arr[tuple(slice(l - o, h - o) for l, h, o in zip(lo, hi, b.lo))]
        inter = int(np.logical_and(sa, sb).sum())
    return 2.0 * inter / (a.n + b.n)


# =============================================================================
# prediction, exactly as the benchmark
# =============================================================================

def prepare_case(predictor, ct_path, tmp):
    """-> (data tensor (1, z, y, x) for the sliding window, bbox, original shape, props)."""
    ct, data, props = FD.read_ct_as_voxtell(ct_path, tmp)
    data_t, bbox, orig_shape = predictor.preprocess(data)
    return data_t, bbox, orig_shape, props


def predict_masks(predictor, data_t, bbox, orig_shape, prompts):
    """-> uint8 array (n_prompts, *orig_shape): VoxTell's predict_single_image after preprocessing."""
    import torch
    from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image
    emb = FC.text_embedding(predictor, prompts)
    logits = predictor.predict_sliding_window_return_logits(data_t, emb)
    with torch.no_grad():
        pred = (logits > 0).cpu().numpy()
    del logits
    full = np.zeros([pred.shape[0], *orig_shape], dtype=np.uint8)
    return insert_crop_into_image(full, pred, bbox)


def mask_to_image(mask, props, tmp, name="pred"):
    """VoxTell's writer (NibabelIOWithReorient.write_seg) -> SimpleITK image on the original CT grid."""
    p = Path(tmp) / f"{name}.nii"
    FD.reader().write_seg(mask, str(p), props)
    img = sitk.ReadImage(str(p))
    p.unlink()
    return img


def read_gt(path):
    return sitk.DICOMOrient(sitk.ReadImage(str(path)), ORIENT)


# =============================================================================
# one cohort
# =============================================================================

def _stamp_ok(d, stamp):
    s = FC.read_json(Path(d) / "eval_stamp.json")
    return s == stamp


def _prepare_dir(d, stamp):
    """Reuse d only if it was made with the same model and settings, else move it aside."""
    d = Path(d)
    if d.exists() and not _stamp_ok(d, stamp):
        old = d.parent / f"{d.name}_old_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        d.rename(old)
        FC.log(f"settings changed: earlier results moved to {old}")
    (d / "per_case").mkdir(parents=True, exist_ok=True)
    FC.write_json(d / "eval_stamp.json", stamp)


def evaluate_cohort(predictor, targets, *, cohort, data_root, cases, structures, sets, ft_dir=None,
                    zs_dir=None, run_info=None, ct_pattern=C.CT_PATTERN, gt_pattern=C.GT_PATTERN,
                    prompt_batch=14, crop_z=(), save_masks="none", nsd_taus=(1.0, 2.0, 3.0),
                    apl_taus=(1.0,), errlog=None, ft_stamp=None, zs_stamp=None):
    """Evaluate `sets` (list of prompt-set dicts from ft_prompts.prompt_set) on `cases`.

    ft_dir: results of the fine-tuned model (adapters on); None = skip.
    zs_dir: results of zero-shot VoxTell (adapters off); shared by all folds; None = skip.
    Per case: <dir>/per_case/<case>.csv; at the end <dir>/results.csv. Finished cases
    are skipped (rerun to resume)."""
    run_info = run_info or {}
    jobs = []
    if zs_dir is not None:
        _prepare_dir(zs_dir, zs_stamp)
        jobs.append(("zs", Path(zs_dir)))
    if ft_dir is not None:
        if not targets:
            raise ValueError("fine-tuned evaluation needs the adapters")
        _prepare_dir(ft_dir, ft_stamp)
        jobs.append(("ft", Path(ft_dir)))
    ct_paths = FD.discover_cases(data_root, ct_pattern)
    missing = [c for c in cases if c not in ct_paths]
    if missing:
        raise FileNotFoundError(f"{len(missing)} cases have no CT in {data_root}: {missing[:5]}")
    order = sorted(sets, key=lambda s: (s["language"] != C.ANALYSIS["reference_language"], s["name"]))
    sel = FC.HIO.parse_case_selection(save_masks)

    for ci, case in enumerate(cases, 1):
        todo = [(m, d) for m, d in jobs if not (d / "per_case" / f"{case}.csv").exists()]
        if not todo:
            FC.log(f"[{cohort}] {case} [{ci}/{len(cases)}]: done earlier")
            continue
        t_case = time.time()
        gt_files = {s: FD.gt_path(data_root, case, s, gt_pattern) for s in structures}
        gts = {}
        for s, f in gt_files.items():
            if f is None:
                continue
            g = read_gt(f)
            a = sitk.GetArrayFromImage(g) > 0
            if a.any():
                gts[s] = (g, a)
        if not gts:
            for _, d in todo:
                FC.write_rows(d / "per_case" / f"{case}.csv", [dict(case=case, note="no GT")])
            continue
        with tempfile.TemporaryDirectory() as tmp:
            try:
                data_t, bbox, orig_shape, props = prepare_case(predictor, ct_paths[case], tmp)
            except Exception as e:  # noqa: BLE001
                if errlog:
                    errlog.add(case, "", "", "read-ct", e)
                continue
            for model_name, d in todo:
                if targets:
                    VL.set_lora_enabled(targets, model_name == "ft")
                rows, preds, n_err = [], {}, 0
                for st in order:
                    structs = [s for s in structures if s in gts and s in st["prompts"]]
                    for k in range(0, len(structs), max(1, prompt_batch)):
                        chunk = structs[k:k + max(1, prompt_batch)]
                        prompts = [st["prompts"][s] for s in chunk]
                        t0 = time.time()
                        try:
                            masks = predict_masks(predictor, data_t, bbox, orig_shape, prompts)
                        except Exception as e:  # noqa: BLE001
                            n_err += 1
                            if errlog:
                                errlog.add(case, ",".join(chunk), f"{model_name}:{st['name']}", "predict", e)
                            FC.clear_vram()
                            continue
                        sec = (time.time() - t0) / len(chunk)
                        for j, s in enumerate(chunk):
                            try:
                                gimg, gt = gts[s]
                                pimg = sitk.DICOMOrient(mask_to_image(masks[j], props, tmp), ORIENT)
                                pg = FD.to_reference(pimg, gimg, sitk.sitkNearestNeighbor, 0)
                                pred = sitk.GetArrayFromImage(pg) > 0
                                if s in crop_z:
                                    pred = HM.crop_to_gt_slices(pred, gt)
                                sx, sy, sz = gimg.GetSpacing()
                                sc, _ = HM.evaluate(pred, gt, (sz, sy, sx), metrics=METRICS,
                                                    nsd_taus=nsd_taus, apl_taus=apl_taus, keep_details=False)
                                preds[(st["name"], s)] = Sparse(pred)
                                rows.append(dict(cohort=cohort, model=model_name, **run_info, case=case,
                                                 structure=s, set=st["name"], language=st["language"],
                                                 level=st["level"], prompt=st["prompts"][s],
                                                 eval_region="gt_slices" if s in crop_z else "full",
                                                 spacing_mm=f"{sx:.3f}x{sy:.3f}x{sz:.3f}",
                                                 seconds=round(sec, 2), **sc))
                                if sel is None or case in sel:
                                    FC.HIO.save_mask_nrrd(
                                        pg, d / "masks" / case / f"{case}_{s}_{st['name']}.seg.nrrd")
                            except Exception as e:  # noqa: BLE001
                                n_err += 1
                                if errlog:
                                    errlog.add(case, s, f"{model_name}:{st['name']}", "score", e)
                        del masks
                        FC.clear_vram()
                for r in rows:
                    ref = FP.reference_set_for(r["set"])
                    if ref != r["set"] and (ref, r["structure"]) in preds:
                        r["ref_set"] = ref
                        r["agree_ref_dice"] = round(sparse_dice(preds[(r["set"], r["structure"])],
                                                                preds[(ref, r["structure"])]), 4)
                    else:
                        r["ref_set"], r["agree_ref_dice"] = "", ""
                if n_err:
                    # not marked done: the next run redoes this case
                    FC.write_rows(d / "per_case" / f"{case}.incomplete", rows)
                    FC.log(f"[{cohort}] {case} {model_name}: {n_err} errors, will be redone (errors.csv)")
                    continue
                FC.write_rows(d / "per_case" / f"{case}.csv", rows)
                mean = np.mean([float(r["dice"]) for r in rows]) if rows else float("nan")
                FC.log(f"[{cohort}] {case} [{ci}/{len(cases)}] {model_name}: {len(rows)} contours, "
                       f"mean Dice {mean:.3f} ({time.time() - t_case:.0f}s)")
    if targets:
        VL.set_lora_enabled(targets, True)
    for _, d in jobs:
        merge_results(d)


def merge_results(d):
    d = Path(d)
    rows = []
    for f in sorted((d / "per_case").glob("*.csv")):
        rows += [r for r in FC.read_rows(f) if r.get("dice") not in (None, "")]
    if rows:
        FC.write_rows(d / "results.csv", rows)
    return rows


# =============================================================================
# batch-invariance check
# =============================================================================

def check_batch_invariance(predictor, ct_path, prompts, batch=None):
    """Logits of each prompt predicted alone vs together in one call.
    -> dict(max_abs_logit_diff, n_voxels_differ, min_dice). VoxTell decodes every prompt
    separately (no self-attention between prompts), so the only differences are float
    rounding: VoxTell accumulates the sliding-window logits in float16, whose step is
    ~0.004 at |logit| 8, so a diff of that order with 0 voxels changed is a pass."""
    import torch
    batch = batch or len(prompts)
    with tempfile.TemporaryDirectory() as tmp:
        data_t, bbox, orig_shape, props = prepare_case(predictor, ct_path, tmp)
        together = []
        for k in range(0, len(prompts), batch):
            emb = FC.text_embedding(predictor, prompts[k:k + batch])
            together.append(predictor.predict_sliding_window_return_logits(data_t, emb).float().cpu())
        together = torch.cat(together)
        diffs, ndiff, dices = [], 0, []
        scale = float(together.abs().max())
        for i, p in enumerate(prompts):
            alone = predictor.predict_sliding_window_return_logits(
                data_t, FC.text_embedding(predictor, [p])).float().cpu()[0]
            diffs.append(float((alone - together[i]).abs().max()))
            a, b = alone > 0, together[i] > 0
            ndiff += int((a ^ b).sum())
            s = int(a.sum() + b.sum())
            dices.append(1.0 if s == 0 else float(2 * (a & b).sum() / s))
    return dict(n_prompts=len(prompts), batch=batch, max_abs_logit_diff=max(diffs), max_abs_logit=scale,
                n_voxels_differ=ndiff, min_dice=min(dices))
