"""
ft_prompts.py -- prompt sets for training and evaluation, read from the benchmark's
prompt files (prompts/<code>_n2.json, unchanged).

A prompt set is named "<language>_<level>" (e.g. "EN_C2", "FA_C3") or "TG263"
(the TG-263 structure name itself, e.g. "Parotid_L"). VoxTell lowercases every
prompt, so lookups here are lowercase as well.
"""

import json
from pathlib import Path

import ft_config as C


def load_language(code, prompt_dir=None):
    """-> (meta, {structure: {level: text}}) for a language code (EN, DE, ES, FA, LG)
    or for a file path."""
    prompt_dir = Path(prompt_dir) if prompt_dir else C.PROMPT_DIR
    p = Path(code)
    if not p.suffix:
        if code.upper() not in C.LANGUAGE_FILES:
            raise ValueError(f"unknown language {code}; known: {sorted(C.LANGUAGE_FILES)} "
                             f"(or give a prompt file path)")
        p = prompt_dir / C.LANGUAGE_FILES[code.upper()]
    if not p.exists():
        raise FileNotFoundError(f"prompt file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    raw = data.get("prompts", data)
    out = {}
    for s, v in raw.items():
        out[s] = {str(k): str(t) for k, t in v.items()} if isinstance(v, dict) else {"C2": str(v)}
    meta = {k: v for k, v in data.items() if k != "prompts"}
    meta["file"] = str(p)
    return meta, out


def parse_set_name(name):
    """'EN_C2' -> ('EN', 'C2'); 'TG263' -> ('TG263', 'name')."""
    name = name.strip()
    if name.upper() == C.TG263:
        return C.TG263, "name"
    if "_" not in name:
        raise ValueError(f"prompt set must look like EN_C2 or be {C.TG263}, got {name!r}")
    lang, level = name.rsplit("_", 1)
    return lang.upper(), level.upper()


def prompt_set(name, structures, prompt_dir=None):
    """-> dict(name, language, level, prompts={structure: text}) for the structures that
    have a prompt at that level (structures without one are left out)."""
    lang, level = parse_set_name(name)
    if lang == C.TG263:
        prompts = {s: C.TG263_NAMES.get(s, s) for s in structures}
    else:
        _, table = load_language(lang, prompt_dir)
        prompts = {s: table[s][level] for s in structures if s in table and level in table[s]}
    return dict(name=f"{lang}_{level}" if lang != C.TG263 else C.TG263, language=lang, level=level,
                prompts=prompts)


def training_prompts(structures, languages=C.TRAIN_LANGUAGES, levels=C.TRAIN_LEVELS, prompt_dir=None):
    """-> {language: {structure: [texts]}} (one text per level)."""
    out = {}
    for lang in languages:
        _, table = load_language(lang, prompt_dir)
        out[lang] = {}
        for s in structures:
            texts = [table[s][lv] for lv in levels if s in table and lv in table[s]]
            if texts:
                out[lang][s] = list(dict.fromkeys(texts))
    missing = [s for s in structures if not any(s in out[l] for l in languages)]
    if missing:
        raise ValueError(f"no training prompt for {missing} in {languages} {levels}")
    return out


def negative_prompts(languages=C.TRAIN_LANGUAGES):
    C.check_negatives()
    out = {}
    for lang in languages:
        if lang not in C.OUTSIDE_FOV_NEGATIVES:
            raise ValueError(f"no outside-FOV negative prompts for training language {lang}; "
                             f"add them to ft_config.OUTSIDE_FOV_NEGATIVES")
        out[lang] = list(C.OUTSIDE_FOV_NEGATIVES[lang])
    return out


def classify_set(name, train_languages=C.TRAIN_LANGUAGES, train_levels=C.TRAIN_LEVELS):
    """Where a prompt set sits in the seen / unseen grid.

    TG263 names are English abbreviations that never occur in training: counted as
    seen language (EN), unseen wording."""
    lang, level = parse_set_name(name)
    lang_seen = lang in train_languages or lang == C.TG263
    wording_seen = (lang != C.TG263) and level in train_levels
    cell = f"{'seen' if lang_seen else 'unseen'} language / {'seen' if wording_seen else 'unseen'} wording"
    return dict(language_seen=lang_seen, wording_seen=wording_seen, cell=cell)


def reference_set_for(name, reference_language=C.ANALYSIS["reference_language"]):
    """The English set a prompt set is compared with: same level (DE_C3 -> EN_C3);
    TG263 names -> EN_C2 (the canonical name)."""
    lang, level = parse_set_name(name)
    if lang == C.TG263:
        return f"{reference_language}_C2"
    return f"{reference_language}_{level}"


def all_prompt_texts(sets):
    return sorted({t for st in sets for t in st["prompts"].values()})
