"""
ft_config.py -- the locked design of the VoxTell fine-tuning arm, in one place.

Every default used by exp_ft.py comes from here. Change a value only before the
first test fold is evaluated; config.json of every run records what was used.

Design (fixed in writing on 5 December 2026, before the first test fold was evaluated):
  * LoRA on the prompt decoder only (cross-attention q,k,v,o + FFN of all 6 layers,
    plus the text / bottleneck / decoder-channel projection MLPs). Text encoder,
    image encoder and image decoder stay frozen.
  * rank 16, alpha 32, B initialised to zero (step 0 == VoxTell).
  * AdamW, peak LR 5e-4 (LR sanity check over 1e-4 / 5e-4 / 1e-3 on fold-0 inner
    validation only), 500 warm-up iterations, cosine decay to 0, no weight decay,
    gradient clipping 1.0.
  * 10,000 iterations, batch 2, 192^3 patches, validation every 500 iterations on
    inner-validation patients, the best checkpoint is kept.
  * Training prompts: EN + DE canonical names (C2), 50:50.
    2 positive + 1 negative prompt per patch; negatives are organs that are never
    in a head-and-neck CT (abdominal organs), never an un-contoured H&N OAR and
    never a pelvic test structure.
  * No left-right mirroring. Spatial (rotation, scaling) and intensity
    augmentation as in nnU-Net, with smaller rotation / scaling ranges.
  * 5-fold patient-level cross-validation; ~10% of each training pool is held out
    as inner validation.

Deviation from the design note, and why: no LoRA dropout. The adapters are
"weight-space" LoRA (needed because nn.MultiheadAttention reads its weight
tensors directly), and weight-space LoRA has no input path to drop. VoxTell's own
dropout (p = 0.1 inside the prompt-decoder layers) is kept active during training.
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PROMPT_DIR = REPO / "prompts"                     # the prompt files as run (head and neck; pelvis in prompts/pelvis)

# --------------------------------------------------------------------------- data layout
CT_PATTERN = "{case}_IMG_CT.nrrd"                   # HaN-Seg layout, also the converted TUM cohort
GT_PATTERN = "{case}_OAR_{structure}.seg.nrrd"

# the 14 OARs reported for the TUM cohort (benchmark paper)
OARS_HN = ("Bone_Mandible", "Brainstem", "Cavity_Oral", "Cochlea_L", "Cochlea_R", "Glnd_Submand_L",
           "Glnd_Submand_R", "OpticChiasm", "OpticNrv_L", "OpticNrv_R", "Parotid_L", "Parotid_R",
           "Pituitary", "SpinalCord")

# --------------------------------------------------------------------------- prompts
# language code -> prompt file (levels C2 = canonical name, C3 = sentence) in PROMPT_DIR
LANGUAGE_FILES = {"EN": "en_n2.json", "DE": "de_n2.json", "ES": "es_n2.json",
                  "FA": "fa_n2.json"}
TG263 = "TG263"            # pseudo-language: the TG-263 structure name itself (e.g. "Parotid_L")
# structure keys that are not the TG-263 name (the TG263 prompt set uses the TG-263 name)
TG263_NAMES = {"BowelBag": "Bag_Bowel"}

TRAIN_LANGUAGES = ("EN", "DE")
TRAIN_LEVELS = ("C2",)

# evaluation prompt sets ("<language>_<level>", or "TG263"); EN_<level> is the reference
EVAL_SETS = ("EN_C2", "EN_C3", "DE_C2", "DE_C3", "ES_C2", "ES_C3", "FA_C2", "FA_C3", "TG263")

# Negative prompts: organs that are never inside a head-and-neck planning CT. The training
# languages need an entry each. Pelvic test structures (bladder, rectum, prostate, femoral
# heads, ...) must NOT appear here, otherwise the pelvic forgetting check is contaminated.
OUTSIDE_FOV_NEGATIVES = {
    "EN": ("liver", "spleen", "left kidney", "right kidney", "pancreas", "gallbladder"),
    "DE": ("Leber", "Milz", "linke Niere", "rechte Niere", "Bauchspeicheldrüse", "Gallenblase"),
    "ES": ("hígado", "bazo", "riñón izquierdo", "riñón derecho", "páncreas", "vesícula biliar"),
}
# word starts that must never occur in a negative prompt (pelvic test structures); matched at
# the start of a word, so "gallbladder" / "Gallenblase" are allowed and "urinary bladder" is not
FORBIDDEN_NEGATIVE_WORDS = ("bladder", "blase", "harnblase", "rectum", "rektum", "prostat", "femoral",
                            "femur", "oberschenkel", "hüft", "penile", "penis", "urethra", "harnröhre",
                            "anal", "seminal", "samenbläschen", "vejiga", "recto", "próstata", "cabeza femoral")

# --------------------------------------------------------------------------- LoRA
LORA = dict(modules=["prompt_decoder"], pd_targets=["attn", "mlp", "proj"], attn_proj="qkvo",
            pd_layers="all", rank=16, alpha=32.0)

# --------------------------------------------------------------------------- training
TRAIN = dict(
    iterations=10_000,
    batch_size=2,
    accumulate=1,                 # batch 1 x accumulate 2 is the same batch on small GPUs
    lr=5e-4,
    lr_candidates=(1e-4, 5e-4, 1e-3),
    warmup=500,
    schedule="cosine",
    weight_decay=0.0,
    grad_clip=1.0,
    n_pos=2,
    n_neg=1,
    fg_prob=0.85,                 # share of patches centred on a contoured OAR (VoxTell: 85 %)
    val_every=500,
    n_val_patches=48,
    log_every=50,
    deep_supervision=True,        # 5 scales, weights 1, 1/2, ... 1/16 (normalised)
    amp="auto",                   # bf16 where supported, else fp16 with loss scaling
    grad_checkpoint=True,
    workers=4,
)

# augmentation (nnU-Net style, NO mirroring)
AUG = dict(
    # rotation in physical space, uniform in [-d, d] degrees about the z (in-plane), y and x
    # axes. Out-of-plane tilts are kept small: with 2-3 mm slices a 192-slice patch is
    # 40-60 cm long in z, and a large tilt would need a huge input block.
    p_rotation=0.2, rotation_deg=(15.0, 5.0, 5.0),
    p_scaling=0.2, scaling=(0.85, 1.15),      # isotropic zoom
    p_noise=0.1, noise_variance=(0.0, 0.1),
    p_blur=0.2, blur_sigma=(0.5, 1.0),
    p_brightness=0.15, brightness=(0.75, 1.25),
    p_contrast=0.15, contrast=(0.75, 1.25),
    p_lowres=0.25, lowres_scale=(0.5, 1.0),
    p_gamma_invert=0.1, p_gamma=0.3, gamma=(0.7, 1.5),
)

# --------------------------------------------------------------------------- split
SPLIT = dict(n_folds=5, split_seed=0, val_frac=0.10, min_val=2)

# --------------------------------------------------------------------------- analysis
ANALYSIS = dict(
    fail_dice=0.5,                # a contour "fails" below this Dice
    n_boot=5000,
    ci=0.95,
    noninferiority_margin=0.02,   # retention: fine-tuned may not be worse than this (Dice)
    reference_language="EN",
)


def all_negatives():
    return sorted({p for v in OUTSIDE_FOV_NEGATIVES.values() for p in v})


def check_negatives():
    """Raise if a negative prompt names a pelvic test structure."""
    import re
    bad = [p for p in all_negatives()
           if any(re.search(r"\b" + re.escape(w), p.lower()) for w in FORBIDDEN_NEGATIVE_WORDS)]
    if bad:
        raise ValueError(f"negative prompts name pelvic test structures: {bad}")
