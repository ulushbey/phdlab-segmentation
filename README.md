# phdlab-segmentation

Code, Kaggle notebooks and result tables for two studies built on the progressive hierarchical decoder (PHD):

| | Article | Data |
|---|---|---|
| **Paper 1** | *Sharpen or suppress? A multi-seed re-evaluation of high-frequency feature enhancement in transformer-based polyp segmentation* | PraNet polyp split (Kvasir-SEG, CVC-ClinicDB, CVC-ColonDB, ETIS, CVC-300), BKAI-IGH NeoPolyp, PolypGen |
| **Paper 2** | *Does the decoder still matter? A factorial study of encoder–decoder pairs for medical image segmentation across dermoscopy, breast ultrasound and histology* | ISIC 2018 Task 1, BUSI, GlaS |

Code: Ulugbek Hudayberdiev (ulushbey@gmail.com), written with the assistance of a large language model (see "How the code was written").
Both papers are manuscripts; their references will be added here once they are published.
The PHD decoder and the FFE module are re-implemented from their published description (Mirzamitdinov, Musaev and Youn,
IEEE Access 14, 2026, doi:10.1109/ACCESS.2026.3733086); the original FFE code was not preserved. S. Mirzamitdinov, the
first author of that article, is a co-author of both papers.

Every number in the two manuscripts is produced by the scripts in this repository. Nothing is estimated by hand.

## Contents

| Folder | What it holds |
|---|---|
| `phdlab/` | data indexing (`data.py`, including near-duplicate grouping for BUSI), models (`models/phd.py` with all ablation switches; `models/frequency.py` with the re-implemented FFE, the signed static gain SHG, the adaptive frequency gate AFG and the SE/FCA controls; `models/external.py`, the wrapper for the official EMCAD and G-CASCADE decoders), training (`train.py`), metrics, speed and size measurement (`efficiency.py`) and the run queues (`runqueue.py`) |
| `analysis/` | every table and figure: `paper1_stats.py`, `paper2_stats.py`, `paper2_ext.py` (the six-decoder extension of Paper 2), `qualitative.py`, `difficulty.py`, `paper1_sensitivity.py` and `paper1_revision.py` |
| `notebooks/` | ready Kaggle notebooks; `make_notebooks.py` regenerates them |
| `results/paper1`, `results/paper2`, `results/paper2_ext` | the tables (CSV and Markdown) and figures behind the manuscripts, as written by the analysis scripts (see *Result files and the articles* below for how they map onto the article tables). `results/paper1/polypgen_blank_frames.csv` lists the 125 PolypGen frames whose released reference mask is blank |
| `tests/` | `smoke_test.py` runs the whole pipeline on synthetic data on a CPU |

Each paper has its own Zenodo record, which holds the configuration, training log and per-image test results of
every run together with the version of this code used for the article: Paper 1,
[doi:10.5281/zenodo.25444357](https://doi.org/10.5281/zenodo.25444357); Paper 2,
[doi:10.5281/zenodo.25704377](https://doi.org/10.5281/zenodo.25704377) (version 1.1.0, which adds the EMCAD and G-CASCADE
extension; doi:10.5281/zenodo.25492116 resolves to the latest version). The trained weights of the seed-0 runs are
available from the corresponding author on request (ulushbey@gmail.com).

## Install

```bash
pip install -r requirements.txt     # Kaggle and Colab images already contain torch and torchvision
python -m tests.smoke_test --tmp /tmp/phdlab_smoke   # optional check, CPU only, a few minutes
```

## Data

Download each dataset from its provider (see the dataset references in the articles) and build the index files.
Validation images are always held out from the training data; test sets are never used for model selection.

```bash
python -m phdlab.data --dataset polyp    --src <PraNet folder with TrainDataset/ and TestDataset/> --out data
python -m phdlab.data --dataset bkai     --src <bkai-igh-neopolyp>    --out data
python -m phdlab.data --dataset polypgen --src <PolypGen folder>      --out data
python -m phdlab.data --dataset isic2018 --src <ISIC 2018 Task 1>     --out data
python -m phdlab.data --dataset busi     --src <Dataset_BUSI_with_GT> --out data   # near-duplicates kept in one split
python -m phdlab.data --dataset glas     --src <GlaS folder>          --out data
```

Two data issues matter for anyone who reuses these sets:

* **PolypGen:** 125 of the 1,536 single frames have an all-zero reference mask (normal mucosa, resection sites,
  stool). Dice is undefined or degenerate on them, so Paper 1 excludes them from every Dice-based analysis and reports
  false-alarm rates on them separately (Supplementary Tables S2, S3 and S5 of Paper 1).
* **BUSI:** the dataset contains near-identical images. `phdlab.data` groups images whose 64-bit difference hashes
  differ in at most 4 bits (95 groups covering 206 images) and splits the groups 70/10/20, stratified by class, so
  that no group crosses partitions (454 / 64 / 129 images).

## Train

On Kaggle (as in the articles): zip this folder as `phdlab_repo/` inside `phdlab_code.zip`, upload it as a private
dataset named `phdlab-code`, attach it and the data to the notebook, choose *GPU T4 x2* and run *Save & Run All*.

| Notebook | Runs | Time on T4 x2 |
|---|---|---|
| `paper1_kaggle.ipynb` | 39 (13 configurations × 3 seeds), set `CHUNK = 0`, then `1` | about 8 h in total (16.0 GPU hours) |
| `paper1_sensitivity_kaggle.ipynb` | 9 (baseline, FFE, AFG-CS × 3 seeds, 80 epochs, no early stopping) | about 3.7 h (5.4 GPU hours of training) |
| `paper1_revision_kaggle.ipynb` | 16 (revision, 80 epochs, no early stopping: SE, FCA, AFG-CS-full and FFE with a 100-fold gain learning rate × 3 seeds; baseline and AFG-CS with seeds 3 and 4), `CHUNK = 0`, then `1` | about 3 h per chunk |
| `paper1_revision_confirm_kaggle.ipynb` | 5 (revision: AFG-CS-full with seeds 3 and 4 at 80 epochs, and with seeds 0-2 under early stopping) | about 1.7 h |
| `paper2_kaggle.ipynb` | 150 (108 factorial + 42 ablation), `CHUNK = 0, 1, 2` | about 7.5 h in total (14.8 GPU hours) |
| `phdlab_p2_ext_chunk0.ipynb`, `phdlab_p2_ext_chunk1.ipynb` | 72 (extension of Paper 2: EMCAD and G-CASCADE with the three encoders on the three datasets × 3 seeds, and both with deep supervision and PVTv2-B2 × 3 seeds), 36 per notebook | about 3.1 h per notebook (10.7 GPU hours of training in total) |
| `analysis_kaggle.ipynb` | all tables and figures from the attached run outputs | about 15 min |

### Paper 2 extension: EMCAD and G-CASCADE

The extension adds two recent decoders, EMCAD (Rahman et al., CVPR 2024) and G-CASCADE (Rahman and Marculescu, WACV
2024), to the factorial of Paper 2 under the same recipe. Their official code is distributed under the UT Austin
Research License, which does not allow redistribution, so it is **not** part of this repository: the extension
notebooks clone the authors' repositories at fixed commits (EMCAD `26c9c31f731f749b62c5fe83f44376dac75f3aa8`,
G-CASCADE `08d76880027bfe14ed79def1eea3d8a4957fbab6`) and `phdlab/models/external.py` imports the decoder classes from
there, unchanged and with their default settings. To run it elsewhere, clone the two repositories at these commits into
one folder and set `PHDLAB_EXTERNAL` to that folder. Each decoder receives the encoder's four stages at the encoder's own
widths and is trained with a single output (the finest prediction for EMCAD, the sum of the four predictions for
G-CASCADE, as in the authors' test code); the deep-supervision runs use the multi-output losses of the authors' training
scripts. `docs/paper2_extension_analysis_plan.md` is the analysis plan of the extension, written before any extension
result was seen. One analysis was added after the results had been seen and is reported as post hoc: the decoder test
repeated without EMCAD or without G-CASCADE (`f6_drop` in `results/paper2_ext/p2_ext_numbers.json`).

Finished runs (`summary.json` present) are skipped, so a chunk can be restarted; `--import-results` copies runs
from earlier notebook versions. Locally:

```bash
python -m phdlab.runqueue --paper 1 --list --n-chunks 2 --parallel 2
python -m phdlab.runqueue --paper 1 --chunk 0 --n-chunks 2 --parallel 2 --data-root data --out-root results
python -m phdlab.runqueue --paper 1 --sensitivity --parallel 2 --data-root data --out-root results_sensitivity
python -m phdlab.runqueue --paper 1 --revision --chunk 0 --n-chunks 2 --parallel 2 --data-root data --out-root results_revision
python -m phdlab.runqueue --paper 2 --chunk 0 --n-chunks 3 --parallel 2 --data-root data --out-root results
```

One run: `python -m phdlab.train --paper 1 --data-root data --dataset polyp --extra-test bkai,polypgen --freq afg_cs --seed 0 --out-root results`

## Tables and figures

```bash
python -m phdlab.efficiency --paper 1 --out results/efficiency_p1.csv          # needs a GPU
python -m analysis.paper1_stats --results results --data-root data --efficiency results/efficiency_p1.csv --out analysis_p1
python -m analysis.paper2_stats --results results --data-root data --efficiency results/efficiency_p2.csv --out analysis_p2
python -m analysis.paper2_ext --results results results_ext --efficiency results_ext/efficiency_p2_ext.csv --out results/paper2_ext
python -m analysis.qualitative --paper 1 --results results --data-root data --out analysis_p1
python -m analysis.qualitative --paper 2 --results results --data-root data --out analysis_p2
python -m analysis.paper1_sensitivity --results results_sensitivity --difficulty analysis_p1/difficulty.csv --out analysis_p1
python -m analysis.paper1_revision --fl results_sensitivity results_revision results_confirm --es results results_confirm \
    --difficulty analysis_p1/difficulty.csv --out analysis_p1        # Section 5.10 and Supplementary Tables S11a-h
```

## Result files and the articles

The analysis scripts number their outputs in the order in which they compute them, which differs in places from the
article numbering. Paper 1:

| File in `results/paper1/` | Article |
|---|---|
| `table1_configurations_cost` | Table 1 |
| `table2_main_dice`, `table2_main_dice_by_set` | Table 2 |
| `table3_paired_tests` | Table 3 |
| `table5_ablation` | Table 4 |
| `table4_difficulty_regression` | Table 5 |
| `table6_gate_correlations`, `table6_gate_matrix` | Table 6 and Supplementary Table S7 |
| `table7_encoder_generality` | Table 7 |
| `table8_full_metrics` | Table 8 |
| `table_s1_stratified_delta` | Supplementary Table S1 and Fig. 2 |
| `table_s3_blank_masks` | Supplementary Table S2 |
| `table_s4_blank_frame_alarms` | Supplementary Table S3 |
| `table_s5_runs` | Supplementary Table S4 |
| `table_s5b_epoch_vs_dice` | Section 5.8 (training length and Dice) |
| `polypgen_blank_frames.csv` | Supplementary Table S8 |
| `table_s2_polypgen_centres` | Supplementary Table S9 |
| `table_s8_sensitivity_runs`, `table_s8_sensitivity_dice`, `table_s8_sensitivity_paired` | the first nine fixed-length runs (written by `analysis.paper1_sensitivity` in `paper1_sensitivity_kaggle.ipynb`) |
| `s8b.json`, `s11_rows.json` (written by `analysis.paper1_revision`) | Section 5.10 and Supplementary Tables S11a–h: all fixed-length runs and the additional early-stopped runs |

Supplementary Tables S5–S7 (run-level tests of the main comparisons, descriptive comparisons of the other configurations and per-set comparisons of FFE) and the revision analyses of Sections 5.3–5.8 were computed from the same per-image files in the analysis notebook archived with the results (`docs/revision_analysis_notebook.ipynb`: the complete record of the analysis cells for both papers, in the order they were run, with their outputs; its file paths are those of the analysis machine).

Paper 2 (numbering of the manuscript submitted to Computer Methods and Programs in Biomedicine):

| File in `results/paper2/` | Article |
|---|---|
| `table2_configurations_cost` | Table 2 (the four decoders of the factorial) |
| `table3_grid_dice` | Table 3 |
| `table4_grid_hd95` | Table 4 |
| `table4_grid_nsd` | Table 5 |
| `table5_anova_by_dataset` | Table 6 |
| `table6a_friedman` | Fig. 4 (ranks over the nine dataset–encoder blocks) |
| `table6b_phd_pairwise`, `table6b_phd_pairwise_matrix` | the image-level columns of Supplementary Table S5 |
| `table6c_mismatch_did` | the image-level difference-in-differences of Section 3.4 |
| `table7_phd_ablation` | Table 8 and Fig. 5: Dice, HD95 and NSD of each variant and the image-level comparisons |
| `runs_overview` | Supplementary Table S2 (the rows starting with `p2_`) |
| `data_blank_masks` | the check that no test image has an empty reference mask |

| File in `results/paper2_ext/` (written by `analysis.paper2_ext`) | Article |
|---|---|
| `table2_recent_decoders_cost` | Table 2 (EMCAD and G-CASCADE) |
| `table9_recent_decoders_dice` | Table 9 |
| `table10_anova_six_decoders` | Table 10 |
| `table11_deep_supervision` | Table 11 |
| `tableS6_did_recent_decoders` | Supplementary Table S6 |
| `ext_runs` | the extension rows of Supplementary Table S2 and the shaded band of Fig. 2 |
| `p2_ext_numbers.json` | every number of Section 3.6 and the other sentences on the extension |

The run-level analyses of the four-decoder factorial (Table 7, the variance components and bounds of Section 3.2,
Supplementary Tables S3 and S4 and the run-level columns of Supplementary Table S5) were computed from the same per-run
files in the cells recorded in `docs/paper2_analysis_record.ipynb`, which is archived in the code package of the Paper 2
Zenodo record. Table 12 compares our results with values published in other studies, which are cited there. The
figures in `results/` are the versions that the analysis scripts draw; the article figures were redrawn from the same
tables for publication.

## Protocol summary

| | Paper 1 | Paper 2 |
|---|---|---|
| Input size | 352 × 352 | 256 × 256 |
| Optimiser | AdamW, lr 1e-4, weight decay 1e-4, cosine to 1e-6 | same |
| Batch / precision | 16 / FP16 autocast | same |
| Epochs (patience) | 80 (15) | ISIC 2018 40 (10), BUSI 100 (20), GlaS 200 (30) |
| Loss | weighted BCE + weighted IoU (PraNet structure loss) | same |
| Augmentation | flips, 90° rotations, colour jitter, Gaussian blur | same |
| Model selection | best Dice on the held-out validation split | same |
| Seeds | 0, 1 and 2 for every configuration | same |
| Statistics | Wilcoxon signed-rank on seed-averaged images, bootstrap CI, Holm; OLS with HC3 errors; Spearman | two-way and pooled ANOVA (η², partial ω²), Friedman–Nemenyi, Wilcoxon + Holm, difference-in-differences |

## Notes on the archived outputs

* `best_epoch` in each run's `summary.json` and in the run tables is the 0-based index of the selected epoch; the
  articles count epochs from 1 (selected epoch = `best_epoch` + 1).
* The multiply–accumulate counts in `results/paper1/table1_configurations_cost.*` and
  `results/paper2/table2_configurations_cost.*` were recounted with the corrected counter in `phdlab/efficiency.py`
  (fvcore's default handles undercount broadcast matrix products, such as the DCT band split, and skip PVTv2's fused
  attention). Frames per second are as measured on Kaggle.
* `docs/paper2_analysis_plan.md` is the analysis plan of Paper 2 as written before the first training run, and
  `docs/paper2_extension_analysis_plan.md` that of the extension, written before any extension result was seen.

## How the code was written

The training, evaluation and analysis code was written with the assistance of a large language model
(Claude Opus 5.5, Anthropic) under the direction of Ulugbek Hudayberdiev, who reviewed it; the articles declare this use.

## License and citation

MIT (see `LICENSE`). Please cite the articles; to cite the code and the archived results, use the Zenodo record of
the paper concerned (Paper 1: doi:10.5281/zenodo.25444357; Paper 2: doi:10.5281/zenodo.25704377). `CITATION.cff`
describes this repository.
