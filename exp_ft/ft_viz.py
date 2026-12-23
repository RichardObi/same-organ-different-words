"""
ft_viz.py -- figures of the fine-tuning arm (PNG, 400 dpi, page width 7.2 in).

  fig1_language_gap.png      PRIMARY: each prompt set's Dice gap to English, zero-shot vs fine-tuned
  fig2_delta_by_set.png      fine-tuned - zero-shot Dice per prompt set, one panel per cohort
                             (other cohorts: non-inferiority margin drawn)
  fig3_per_oar_heatmap.png   fine-tuned - zero-shot Dice per OAR x prompt set (TUM)
  fig4_paired_scatter.png    zero-shot vs fine-tuned Dice for every contour, one panel per prompt set
  fig5_training_curves.png   inner-validation Dice and training loss over iterations
  fig6_selfcheck.png         cross-lingual self-check AUROC, zero-shot vs fine-tuned
  fig7_learning_curve.png    test Dice vs number of training patients (if K runs exist)
  fig8_seeds.png             fold-0 test Dice per seed (if several seeds exist)
  fig9_negative_transfer_<cohort>.png  OARs prompted with a training negative (kidneys on pelvic CTs): zero-shot vs
                             fine-tuned Dice and empty masks per prompt set, and the change beyond the other OARs
"""

from pathlib import Path

import numpy as np

import ft_prompts as FP

PAGE_W = 7.2                      # in, full page width
SIZES = (9, 8, 7)                 # base, annotation/legend, ticks (pt)
GREY = "#7f7f7f"
ZS_C = "#9a9a9a"                  # zero-shot: neutral grey
SEEN_C = "#1f5fa8"                # fine-tuned, language seen in training: blue
UNSEEN_C = "#d9822b"              # fine-tuned, language not seen in training: orange
COHORT_C = ["#1f5fa8", "#6a3d9a", "#2a9d8f", "#b5651d"]


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    b, m, s = SIZES
    plt.rcParams.update({
        "font.size": b, "axes.titlesize": b, "axes.labelsize": b, "legend.fontsize": m,
        "xtick.labelsize": s, "ytick.labelsize": s, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular", "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.8})
    return plt


def _order(name):
    lang, level = FP.parse_set_name(name)
    langs = ["EN", "DE", "ES", "FA", "LG", "TG263"]
    return (langs.index(lang) if lang in langs else 99, level)


def _color(set_name):
    return SEEN_C if FP.classify_set(set_name)["language_seen"] else UNSEEN_C


def _label(set_name):
    c = FP.classify_set(set_name)
    lang, level = FP.parse_set_name(set_name)
    word = {"C2": "name", "C3": "sentence", "C1": "word", "name": "TG-263 name"}.get(level, level)
    lang_txt = "" if lang == "TG263" else f"{lang} "
    mark = "" if c["language_seen"] and c["wording_seen"] else (" *" if c["language_seen"] else " **")
    return f"{lang_txt}{word}{mark}"


def _few_ticks(ax, axis="x", n=4):
    from matplotlib.ticker import MaxNLocator
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_locator(MaxNLocator(nbins=n))


def _save(fig, path):
    fig.savefig(path)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


def fig_language_gap(primary, out, name="fig1_language_gap.png", title="Gap to English, before and after fine-tuning"):
    if not primary:
        return None
    plt = style()
    rows = primary[::-1]
    fig, ax = plt.subplots(figsize=(4.0, 0.38 * len(rows) + 1.1))
    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        c = _color(r["set"])
        ax.errorbar(r["gap_zs"], i + 0.12, xerr=[[r["gap_zs"] - r["gap_zs_lo"]], [r["gap_zs_hi"] - r["gap_zs"]]],
                    fmt="o", mfc="white", mec=ZS_C, ecolor=ZS_C, ms=5, lw=1, zorder=2)
        ax.errorbar(r["gap_ft"], i - 0.12, xerr=[[r["gap_ft"] - r["gap_ft_lo"]], [r["gap_ft_hi"] - r["gap_ft"]]],
                    fmt="o", color=c, ms=5, lw=1, zorder=3)
        sig = "†" if np.isfinite(r.get("p_holm", np.nan)) and r["p_holm"] < 0.05 else ""
        ax.text(1.02, i, f"{r['delta_gap']:+.3f}{sig}", transform=ax.get_yaxis_transform(), va="center",
                fontsize=SIZES[2], color=GREY)
    ax.axvline(0, color=GREY, lw=0.8, ls="--", zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([_label(r["set"]) for r in rows])
    ax.set_xlabel("Dice gap to the English prompt (prompt − English)")
    ax.set_title(title)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", mfc="white", mec=ZS_C, label="zero-shot"),
         Line2D([], [], marker="o", ls="", color=SEEN_C, label="fine-tuned,\nlanguage trained"),
         Line2D([], [], marker="o", ls="", color=UNSEEN_C, label="fine-tuned,\nlanguage new")]
    ax.text(1.02, 1.0, "change", transform=ax.transAxes, va="bottom", fontsize=SIZES[2], color=GREY)
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.2, 1.0))
    ax.margins(x=0.08, y=0.04)
    _few_ticks(ax)
    return _save(fig, out / name)


def fig_delta_by_set(delta_by_cohort, retention, out, margin):
    cohorts = sorted([c for c in delta_by_cohort if delta_by_cohort[c]], key=lambda c: (c != "tum", c))
    if not cohorts:
        return None
    plt = style()
    sets = []
    for c in cohorts:
        for r in delta_by_cohort[c]:
            if r["set"] not in sets:
                sets.append(r["set"])
    fig, axes = plt.subplots(1, len(cohorts), figsize=(min(PAGE_W, 2.3 * len(cohorts) + 1.2),
                                                       0.3 * len(sets) + 1.2), sharey=True, squeeze=False)
    y = {s: i for i, s in enumerate(sets[::-1])}
    for k, (ax, c) in enumerate(zip(axes[0], cohorts)):
        for r in delta_by_cohort[c]:
            i = y[r["set"]]
            ax.errorbar(r["delta_dice"], i, xerr=[[r["delta_dice"] - r["delta_dice_lo"]],
                                                    [r["delta_dice_hi"] - r["delta_dice"]]],
                        fmt="o", color=_color(r["set"]), ms=4, lw=1)
        ax.axvline(0, color=GREY, lw=0.8, ls="--")
        if c != "tum":
            ax.axvline(-margin, color=GREY, lw=0.8, ls=":")
        n = max(r["n_patients"] for r in delta_by_cohort[c])
        ax.set_title(f"{c} (n = {n})")
        ax.set_xlabel("Δ Dice (fine-tuned − zero-shot)")
        ax.margins(x=0.1, y=0.05)
        _few_ticks(ax)
        missing = [st for st in sets if st not in {r["set"] for r in delta_by_cohort[c]}]
        for st in missing:
            ax.text(0, y[st], "n.d.", ha="center", va="center", fontsize=SIZES[2], color=GREY)
        if k == 0:
            ax.set_yticks(list(y.values()))
            ax.set_yticklabels([_label(s) for s in y])
    fig.tight_layout()
    return _save(fig, out / "fig2_delta_by_set.png")


def fig_per_oar(per_oar_rows, out, cohort="tum"):
    if not per_oar_rows:
        return None
    plt = style()
    sets = sorted({r["set"] for r in per_oar_rows}, key=lambda s: [r["set"] for r in per_oar_rows].index(s))
    oars = sorted({r["structure"] for r in per_oar_rows})
    M = np.full((len(oars), len(sets)), np.nan)
    sig = np.zeros_like(M, bool)
    for r in per_oar_rows:
        i, j = oars.index(r["structure"]), sets.index(r["set"])
        M[i, j] = r["delta_dice"]
        sig[i, j] = np.isfinite(r.get("p_holm", np.nan)) and r["p_holm"] < 0.05
    lim = max(0.05, float(np.nanmax(np.abs(M)))) if np.isfinite(M).any() else 0.1
    lim = float(np.ceil(lim * 100) / 100)
    fig, ax = plt.subplots(figsize=(min(PAGE_W, 0.62 * len(sets) + 2.2), 0.3 * len(oars) + 1.3))
    im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(len(oars)):
        for j in range(len(sets)):
            if np.isfinite(M[i, j]):
                v = M[i, j]
                txt = "0.00" if abs(v) < 0.005 else f"{v:+.2f}"
                ax.text(j, i, txt + ("†" if sig[i, j] else ""), ha="center", va="center",
                        fontsize=SIZES[2] - 1 if len(sets) > 8 else SIZES[2],
                        color="white" if abs(v) > 0.6 * lim else "black")
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([_label(s) for s in sets], rotation=45, ha="right")
    ax.set_yticks(range(len(oars)))
    ax.set_yticklabels(oars)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Δ Dice (fine-tuned − zero-shot)")
    cb.set_ticks([-lim, 0, lim])
    ax.set_title(f"Change per OAR and prompt ({cohort})")
    return _save(fig, out / f"fig3_per_oar_heatmap_{cohort}.png")


def fig_paired_scatter(contours, out, cohort="tum"):
    if not contours:
        return None
    plt = style()
    sets = []
    for r in contours:
        if r["set"] not in sets:
            sets.append(r["set"])
    sets = sorted(sets, key=_order)
    ncol = 3 if len(sets) > 4 else len(sets)
    nrow = int(np.ceil(len(sets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(PAGE_W, 2.2 * nrow + 0.3), sharex=True, sharey=True,
                             squeeze=False)
    for k, s in enumerate(sets):
        ax = axes[k // ncol][k % ncol]
        rr = [r for r in contours if r["set"] == s]
        x = np.array([r["zs_dice"] for r in rr])
        y = np.array([r["ft_dice"] for r in rr])
        ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--", zorder=0)
        ax.scatter(x, y, s=4, alpha=0.35, color=_color(s), linewidths=0)
        up, down = int(np.sum(y - x > 0.05)), int(np.sum(x - y > 0.05))
        ax.text(0.03, 0.97, f"{_label(s)}\n↑{up}  ↓{down}  (n = {len(rr)})", transform=ax.transAxes,
                va="top", fontsize=SIZES[2])
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        if k // ncol == nrow - 1:
            ax.set_xlabel("zero-shot Dice")
        if k % ncol == 0:
            ax.set_ylabel("fine-tuned Dice")
    for k in range(len(sets), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    fig.suptitle(f"Every contour before and after fine-tuning ({cohort}); ↑/↓: changed by more than 0.05 Dice",
                 x=0.0, ha="left", fontsize=SIZES[0])
    fig.tight_layout()
    return _save(fig, out / f"fig4_paired_scatter_{cohort}.png")


def fig_training_curves(runs, out, main_runs):
    import ft_common as FC
    plt = style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(PAGE_W, 2.6))
    any_ = False
    for name, cfg in runs.items():
        rows = FC.read_rows(Path(cfg["dir"]) / "train_log.csv")
        val = [(float(r["iter"]), float(r["val_dice"])) for r in rows if r.get("kind") == "val" and r.get("val_dice")]
        tr = [(float(r["iter"]), float(r["train_loss"])) for r in rows if r.get("kind") == "train" and r.get("train_loss")]
        main = name in main_runs
        kw = dict(lw=1.2 if main else 0.6, alpha=0.9 if main else 0.35, color=SEEN_C if main else GREY)
        if val:
            a1.plot(*zip(*val), marker="o" if main else None, ms=2, **kw)
            any_ = True
        if tr:
            a2.plot(*zip(*tr), **kw)
    if not any_:
        plt.close(fig)
        return None
    a1.set_xlabel("iteration")
    a1.set_ylabel("inner-validation Dice")
    a1.set_title("Inner-validation Dice")
    a2.set_xlabel("iteration")
    a2.set_ylabel("training loss (BCE + Dice)")
    a2.set_title("Training loss (blue: main runs; grey: others)")
    for a in (a1, a2):
        a.margins(0.04)
    fig.tight_layout()
    return _save(fig, out / "fig5_training_curves.png")


def fig_selfcheck(rows, out, name="fig6_selfcheck.png"):
    rows = [r for r in rows if np.isfinite(r.get("zs_auroc", np.nan)) or np.isfinite(r.get("ft_auroc", np.nan))]
    if not rows:
        return None
    plt = style()
    fig, ax = plt.subplots(figsize=(PAGE_W * 0.55, 0.32 * len(rows) + 1.0))
    for i, r in enumerate(rows[::-1]):
        for m, dy, kw in (("zs", 0.12, dict(mfc="white", mec=ZS_C, ecolor=ZS_C)),
                          ("ft", -0.12, dict(color=_color(r["set"])))):
            v, lo, hi = r[f"{m}_auroc"], r[f"{m}_auroc_lo"], r[f"{m}_auroc_hi"]
            if np.isfinite(v):
                err = [[v - lo], [hi - v]] if np.isfinite(lo) else None
                ax.errorbar(v, i + dy, xerr=err, fmt="o", ms=4, lw=1, **kw)
    ax.axvline(0.5, color=GREY, lw=0.8, ls="--")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([_label(r["set"]) for r in rows[::-1]])
    ax.set_xlabel("AUROC for failures (Dice < 0.5)")
    ax.set_title("Cross-lingual self-check: open = zero-shot, filled = fine-tuned")
    ax.margins(x=0.06, y=0.05)
    return _save(fig, out / name)


def fig_learning_curve(rows, out):
    ks = sorted({r["n_train"] for r in rows})
    if len(ks) < 2:
        return None
    plt = style()
    fig, ax = plt.subplots(figsize=(PAGE_W * 0.55, 2.6))
    sets = sorted({r["set"] for r in rows}, key=_order)
    for s in sets:
        rr = sorted([r for r in rows if r["set"] == s], key=lambda r: r["n_train"])
        ax.plot([r["n_train"] for r in rr], [r["delta_dice"] for r in rr], marker="o", ms=3, lw=1,
                color=_color(s), alpha=0.8)
        ax.annotate(_label(s), (rr[-1]["n_train"], rr[-1]["delta_dice"]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=SIZES[2], color=_color(s))
    ax.axhline(0, color=GREY, lw=0.8, ls="--")
    ax.set_xlabel("training patients")
    ax.set_ylabel("Δ Dice (fine-tuned − zero-shot)")
    ax.set_title("How many local patients fine-tuning needs (fold 0)")
    ax.margins(0.06)
    return _save(fig, out / "fig7_learning_curve.png")


def fig_seeds(rows, out):
    seeds = sorted({r["seed"] for r in rows})
    if len(seeds) < 2:
        return None
    plt = style()
    sets = sorted({r["set"] for r in rows}, key=_order)
    fig, ax = plt.subplots(figsize=(PAGE_W * 0.6, 2.6))
    for j, s in enumerate(sets):
        v = [r["delta_dice"] for r in rows if r["set"] == s]
        ax.scatter(np.full(len(v), j) + np.linspace(-0.12, 0.12, len(v)), v, s=14, color=_color(s))
        ax.plot([j - 0.25, j + 0.25], [np.mean(v)] * 2, color="black", lw=1.2)
    ax.axhline(0, color=GREY, lw=0.8, ls="--")
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([_label(s) for s in sets], rotation=45, ha="right")
    ax.set_ylabel("Δ Dice (fine-tuned − zero-shot)")
    ax.set_title(f"Run-to-run variation: fold 0, {len(seeds)} seeds")
    ax.margins(0.06)
    return _save(fig, out / "fig8_seeds.png")


CAPTIONS = {
    "fig1_language_gap.png": "Dice gap of each prompt set to the English prompt of the same wording (EN name for "
    "names and TG-263 names, EN sentence for sentences), zero-shot (open) and after fine-tuning on English and "
    "German names (filled). Mean over contours; bars: 95 % CI from resampling patients. Number: change of the gap "
    "(fine-tuned minus zero-shot); † Holm-adjusted Wilcoxon p < 0.05 on patient means. * wording not used in "
    "training; ** language not used in training.",
    "fig2_delta_by_set.png": "Fine-tuned minus zero-shot Dice per prompt set and cohort. Mean over contours, 95 % "
    "patient-bootstrap CI; dashed line: no change; dotted line: non-inferiority margin (other cohorts; external "
    "cohorts average the five fold adapters per contour). Blue: language used in training; orange: not. "
    "n.d.: not evaluated.",
    "fig3_per_oar_heatmap": "Mean change in Dice (fine-tuned minus zero-shot) per OAR and prompt set; † Holm-adjusted "
    "Wilcoxon p < 0.05 within each prompt set.",
    "fig4_paired_scatter": "Zero-shot vs fine-tuned Dice of every contour; ↑/↓ count contours that gained or lost "
    "more than 0.05 Dice.",
    "fig5_training_curves.png": "Inner-validation Dice (fixed patches of inner-validation patients, English and "
    "German names) and training loss. Blue: the runs of the main analysis.",
    "fig6_selfcheck.png": "AUROC of the cross-lingual self-check (1 minus Dice between a prompt's contour and the "
    "English prompt's contour) for contours with Dice < 0.5; 95 % patient-bootstrap CI.",
    "fig7_learning_curve.png": "Fold 0: change in Dice against the number of training patients.",
    "fig8_seeds.png": "Fold 0 trained with different seeds: change in test Dice per prompt set; black tick: mean.",
    "fig10_by_group.png": "Change in Dice (fine-tuned − zero-shot) per patient group (tumour site) on the external "
    "cohort; left pooled over OARs and prompt sets, right the English name only. Mean with 95 % patient-bootstrap "
    "CI; dotted line: non-inferiority margin; red: not non-inferior. Right-hand numbers: patients.",
    "fig11_by_adapter.png": "Change in Dice per fold adapter (each trained on a different 80 % of TUM head-and-neck "
    "patients), pooled over OARs and prompt sets of the external cohort: consistency of the effect across adapters.",
    "fig9_negative_transfer.png": "OARs whose English and German names were negative prompts during fine-tuning "
    "(must return nothing on head-and-neck CTs), here the kidneys on pelvic CTs, where they are present. Left: Dice "
    "of zero-shot (open) and fine-tuned VoxTell (filled; mean of the five fold adapters) per prompt set; red: the "
    "exact prompt text was a training negative; right-hand numbers: share of empty fine-tuned masks. The two top "
    "rows pool the exact training negatives and the same organ in other wording or another language. Right: change "
    "in Dice minus the change of the other pelvic OARs in the same patients, mean with 95 % patient-bootstrap CI; "
    "† Holm p < 0.05.",
}


NEG_C = "#b2182b"                 # fine-tuned, prompt text was a training negative: red


def fig_negative_transfer(rows, out, cohort):
    """Left: kidney Dice zero-shot (open) -> fine-tuned (filled) per prompt set, share of empty fine-tuned masks
    printed; red = the exact text was a negative prompt in training. Right: change minus the change of the other
    OARs of the same patients, 95 % patient-bootstrap CI."""
    if not rows:
        return None
    plt = style()
    pooled = [r for r in rows if r["kind"] == "pooled"]
    sets = sorted([r for r in rows if r["kind"] == "set"], key=lambda r: _order(r["row"]))
    items = pooled + sets
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(PAGE_W, 0.34 * len(items) + 1.3), sharey=True,
                                 gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.32))
    ys = np.arange(len(items))[::-1].astype(float)
    if pooled and sets:                                  # a gap between the pooled rows and the per-set rows
        ys[len(pooled):] -= 0.4
    labels = []
    for y, r in zip(ys, items):
        c = NEG_C if r["trained_negative"] else (_color(r["row"]) if r["kind"] == "set" else GREY)
        a1.plot([r["zs_dice"], r["ft_dice"]], [y, y], color="#d0d0d0", lw=1.5, zorder=1)
        a1.plot(r["zs_dice"], y, "o", mfc="white", mec=ZS_C, ms=5, zorder=2)
        a1.plot(r["ft_dice"], y, "o", color=c, ms=5, zorder=3)
        a1.text(1.03, y, f"{r['ft_empty_rate']:.0%}", transform=a1.get_yaxis_transform(), va="center",
                fontsize=SIZES[2], color=GREY)
        if np.isfinite(r["excess_delta"]):
            a2.errorbar(r["excess_delta"], y, xerr=[[r["excess_delta"] - r["excess_lo"]],
                                                    [r["excess_hi"] - r["excess_delta"]]],
                        fmt="o", color=c, ms=4, lw=1)
        sig = "†" if np.isfinite(r.get("p_excess_holm", np.nan)) and r["p_excess_holm"] < 0.05 else ""
        labels.append((_label(r["row"]) if r["kind"] == "set" else r["row"]) + sig)
    a1.set_yticks(ys)
    a1.set_yticklabels(labels)
    a1.set_xlim(-0.02, 1.0)
    a1.set_xlabel("Dice")
    a1.text(1.03, 1.0, "empty\n(ft)", transform=a1.transAxes, va="bottom", fontsize=SIZES[2], color=GREY)
    oars = sorted({s.replace("_", " ") for r in rows for s in r["structures"].split(",")})
    a1.set_title(f"{', '.join(oars)}: zero-shot → fine-tuned")
    a2.axvline(0, color=GREY, lw=0.8, ls="--", zorder=0)
    a2.set_xlabel("change minus change of the other OARs\n(same patients)")
    a2.set_title("beyond the general change")
    _few_ticks(a2)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", mfc="white", mec=ZS_C, label="zero-shot"),
         Line2D([], [], marker="o", ls="", color=NEG_C, label="fine-tuned, text was a\ntraining negative"),
         Line2D([], [], marker="o", ls="", color=SEEN_C, label="fine-tuned, other wording\n(language trained)"),
         Line2D([], [], marker="o", ls="", color=UNSEEN_C, label="fine-tuned, other wording\n(language new)")]
    a2.legend(handles=h, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    return _save(fig, out / f"fig9_negative_transfer_{cohort}.png")


def _ci_rows(ax, rows, label_key, margin=None, title="", xlabel="fine-tuned − zero-shot Dice"):
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows):
        ok = r.get("noninferior", True)
        c = SEEN_C if ok else NEG_C
        ax.errorbar(r["delta_dice"], y, xerr=[[r["delta_dice"] - r["delta_lo"]], [r["delta_hi"] - r["delta_dice"]]],
                    fmt="o", color=c, ms=4, lw=1)
        ax.text(1.02, y, f"n={r['n_patients']}", transform=ax.get_yaxis_transform(), va="center",
                fontsize=SIZES[2], color=GREY)
    ax.axvline(0, color=GREY, lw=0.8, ls="--", zorder=0)
    if margin:
        ax.axvline(-margin, color=NEG_C, lw=0.8, ls=":", zorder=0)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[label_key] for r in rows])
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    _few_ticks(ax)


def fig_by_group(rows, out, cohort, margin):
    """Change per patient group (e.g. tumour site): pooled over prompt sets (left), English name (right)."""
    if not rows:
        return None
    plt = style()
    groups = sorted({r["group"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, 0.32 * len(groups) + 1.2), sharey=True,
                             gridspec_kw=dict(wspace=0.35))
    for ax, sel, title in ((axes[0], "all prompt sets", "all prompt sets"), (axes[1], "EN_C2", "English name")):
        rr = [next(r for r in rows if r["group"] == g and r["sets"] == sel) for g in groups
              if any(r["group"] == g and r["sets"] == sel for r in rows)]
        _ci_rows(ax, rr, "group", margin, title)
    return _save(fig, out / f"fig10_by_group_{cohort}.png")


def fig_by_adapter(rows, out, cohort, margin):
    if not rows:
        return None
    plt = style()
    fig, ax = plt.subplots(figsize=(PAGE_W * 0.55, 0.3 * len(rows) + 1.0))
    rr = [dict(r, label=r["run"].split("_seed")[0]) for r in rows]
    _ci_rows(ax, rr, "label", margin, "per fold adapter (pooled over OARs and prompt sets)")
    return _save(fig, out / f"fig11_by_adapter_{cohort}.png")


def make_all(tables, runs, out):
    import ft_config as C
    import ft_analysis as FA
    out = Path(out)
    made = []
    made.append(fig_language_gap(tables.get("primary", []), out))
    dbc = {c: FA.delta_by_set(ct, 1000) for c, ct in tables.get("contours", {}).items()
           if not c.endswith("_negatives")}             # trained as empty: fig9, not the retention figure
    made.append(fig_delta_by_set(dbc, tables.get("retention", []), out, C.ANALYSIS["noninferiority_margin"]))
    for c, ct in tables.get("contours", {}).items():
        made.append(fig_per_oar(FA.per_oar(ct, 1000), out, c))
        made.append(fig_paired_scatter(ct, out, c))
    made.append(fig_training_curves(runs, out, tables.get("main_runs", [])))
    made.append(fig_selfcheck(tables.get("selfcheck", []), out))
    made.append(fig_learning_curve(tables.get("learning_curve", []), out))
    made.append(fig_seeds(tables.get("seeds", []), out))
    for c, rows in tables.get("negative_transfer", {}).items():
        made.append(fig_negative_transfer(rows, out, c))
    margin = C.ANALYSIS["noninferiority_margin"]
    for c, e in tables.get("external", {}).items():
        made.append(fig_language_gap(e.get("language_gap", []), out, f"fig1_language_gap_{c}.png",
                                     f"{c}: gap to English, before and after fine-tuning"))
        made.append(fig_selfcheck(e.get("selfcheck", []), out, f"fig6_selfcheck_{c}.png"))
        made.append(fig_by_group(e.get("by_group", []), out, c, margin))
        made.append(fig_by_adapter(e.get("by_adapter", []), out, c, margin))
    made = [m for m in made if m]
    lines = ["# Figure captions (draft)", ""]
    for m in made:
        key = next((k for k in CAPTIONS if Path(m).name.startswith(k.replace(".png", ""))), None)
        if key:
            lines += [f"**{Path(m).name}**: {CAPTIONS[key]}", ""]
    (out / "figure_captions.md").write_text("\n".join(lines), encoding="utf-8")
    return made
