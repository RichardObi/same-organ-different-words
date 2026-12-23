# Same organ, different words, different contours

Code, prompts, and aggregate results for the article

> **Same organ, different words, different contours: multilingual prompting in vision–language segmentation of organs at risk**
> Richard Osuala, Preeti Verma, Josef A. Buchner, Melissa C. Olufs, Aida Moafi, Arantxa Mera Errasti, Stephanie E. Combs, Jan C. Peeken
> (manuscript submitted)

The study prompts the text-promptable segmentation model [VoxTell](https://huggingface.co/mrokuss/VoxTell) with organ
names and descriptive sentences in English, German, Spanish, and Farsi and with TG-263 structure keys. It measures how
the prompt language changes the contours of organs at risk on CT, classifies the failures, and evaluates three ways to
handle them: translation to English, a cross-lingual consistency check, and LoRA fine-tuning.

## What is in this repository

| Path | Content |
|---|---|
| `prompts/` | All prompts as run: head and neck (`*_n2.json`), pelvis (`pelvis/`), and the alternative terms of the sensitivity analysis (`sensitivity_alternatives.csv`) |
| `exp_ft/` | Inference, LoRA fine-tuning, evaluation, and statistical analysis (`exp_ft.py` and the `ft_*.py` modules), the run script `run_ft_cv.sh`, and tests |
| `adapter_configuration.json` | The LoRA configuration and the five adapters that were used, read from `exp_ft/ft_config.py` and the training summary |
| `results/` | Aggregate result tables, without any patient-level value |
| `verify_reported_numbers.py` | Recomputes reported numbers from the tables in `results/` |
| `verification_report.txt` | Output of that script |

## Data

The two institutional cohorts are confidential clinical data and cannot be shared. For this reason the repository holds
no images, no contours, and no per-patient or per-contour results. HaN-Seg is publicly available (Podobnik et al., Medical Physics 2023). The adapter weights are not included.

## Checking the reported numbers

```
pip install numpy scipy
python3 verify_reported_numbers.py
```

The script prints one line per number, with the value as printed in the article and the value recomputed from the
tables, and ends with a summary. It covers the 492 reported numbers that follow from aggregate tables. The remaining
numbers need per-contour results and were verified by the authors with the same kind of check on those tables.

## Prompts

Each prompt file maps a structure key to its prompts. Level `C2` is the organ name and `C3` the descriptive sentence.
The English and German head and neck files also hold a single-word level `C1`, which the study did not use. The keys
are the structure names of the HaN-Seg data set, and the TG-263 prompt of a structure is its TG-263 key. The head and
neck files list all 30 HaN-Seg structures, of which the study evaluated 14. The prompt texts are exactly those that
were run.

`sensitivity_alternatives.csv` lists the 47 prompts of the post hoc sensitivity analysis: 33 with a term that a
reviewing clinician preferred and 14 with a Latin form (`action` is `TEST (optional)`).

## Result tables

| Folder | Content |
|---|---|
| `results/primary/` | Zero-shot and fine-tuned results of the three cohorts per prompt set (`delta_by_set_*`), per organ (`per_oar_*`), surface metrics (`surface_by_set_*`), language gaps (`primary_gap`, `language_gap_*`), consistency check (`selfcheck*`), retention (`retention`), comparison with translation in the training cohort (`translate_comparator`), training runs, seeds, and learning curve |
| `results/sensitivity/` | Sensitivity analysis: one line per alternative, cohort, and model, the complete prompt sets, and the reproduction check |
| `results/pelvic_benchmark/` | Pelvic zero-shot results of the first inference pipeline, including majority votes over languages |
| `results/figure_data/` | The numbers behind the figures and behind the table on fine-tuning against translation |

Names used in code and tables: `zs` is zero-shot and `ft` is LoRA fine-tuned. `tum`, `hanseg`, and `tum_pelvis` are
the three cohorts. A prompt set is `<language>_<level>`, for example `DE_C2` for German names, or `TG263`.
`selfcheck` is the cross-lingual consistency check, and `translate_comparator` is the comparison with translation to
English, which is represented by the zero-shot English prompt of the same wording.

## Running the pipeline

The reported results were obtained with Python 3.12.3, VoxTell 0.1.2 (default checkpoint v1.1), PyTorch 2.11.0,
nnU-Net 2.8.1, and SciPy 1.18.1 (`requirements.txt`).

The code expects each cohort in the layout of HaN-Seg, with `<case>_IMG_CT.nrrd` and one
`<case>_OAR_<structure>.seg.nrrd` per contoured structure.

```
export ME=/path/to/work_folder              # data, results, caches
bash exp_ft/run_ft_cv.sh check              # folders, environment, GPU
bash exp_ft/run_ft_cv.sh dry                # 20 training iterations
bash exp_ft/run_ft_cv.sh all                # splits, preprocessing, learning rate, training, evaluation, analysis
```

The stages can also be run one by one (`splits prepare lr train seeds curve eval-tum eval-ext eval-pelvis analyse`).
`analyse-dedup` repeats the analysis without scans that are in a cohort twice, and `sens` and `sens-compare` run the
sensitivity analysis. The header of `run_ft_cv.sh` lists the environment variables for data and result folders. The
stage `benchmark` and the option `--embedding-cache` refer to the first inference pipeline of the study, which is not
part of this repository.

`exp_ft/make_translate_table.py` extends the comparison of fine-tuning with translation to English to all three
cohorts. It needs the per-contour tables that `exp_ft.py analyse` writes.

The design of the fine-tuning experiment is documented at the top of `exp_ft/ft_config.py`.

## Tests

```
pip install pytest
python3 -m pytest exp_ft/tests
```

The tests of the statistical analysis and of the sensitivity analysis run without VoxTell and nnU-Net. The tests of
preprocessing, training, and inference need both.

## Not included

- Images, contours, per-contour result tables, and adapter weights (see Data)
- The first inference pipeline, which produced the pelvic majority votes
- The scripts that draw the figures of the article

## Licence

This repository is released under the Apache License, Version 2.0 (see `LICENSE`).

## Contact

Richard Osuala, Department of Radiation Oncology, TUM Klinikum rechts der Isar, Technical University of Munich
