# Paper 2 — analysis plan for the extension with EMCAD and G-CASCADE

Written on 28 December 2026, while the 72 extension runs were training on Kaggle and before any of their
results had been read. The plan applies the run-level methods of the four-decoder analysis
(`paper2_analysis_plan.md` and the changes listed in the article, Section 2.7) to the extended design without change.
The code that implements it is `analysis/paper2_ext.py` (function `export`).

## Design

* Decoders added: EMCAD (Rahman, Munir and Marculescu, CVPR 2024) and G-CASCADE (Rahman and Marculescu, WACV 2024),
  decoder modules taken unchanged from the official repositories at fixed commits
  (EMCAD `26c9c31f731f749b62c5fe83f44376dac75f3aa8`, G-CASCADE `08d76880027bfe14ed79def1eea3d8a4957fbab6`),
  default settings of the official network classes (`EMCADNet`, `PVT_GCASCADE`).
* Factorial: 3 datasets (ISIC 2018, BUSI, GlaS) × 3 encoders (ResNet-50, MiT-B2, PVTv2-B2) × 2 decoders × 3 seeds
  = 54 runs, trained with the shared recipe of the article (single output: EMCAD finest-stage map, G-CASCADE sum of the
  four stage maps, as in the official test scripts).
* Sensitivity: both decoders with PVTv2-B2 and the deep supervision of the official training scripts
  (EMCAD: loss of each stage map plus the loss of their sum; G-CASCADE: loss of all 15 non-empty combinations of the four
  maps), 3 datasets × 2 decoders × 3 seeds = 18 runs.

## Analyses (unit: the run, summarised by its mean metric over the test images)

1. Per dataset, two-way fixed-effects ANOVA of run-level Dice (and NSD) with encoder (3) and decoder (6) and three seeds
   per cell (54 runs, 36 residual df): Type II F tests, η², partial ω²; decoder variance components
   √(σ²_D + σ²_E×D) / √MS_E.
2. Decoder means, the largest difference between two of them, the upper limit of Tukey's simultaneous 95% intervals for
   that difference (15 pairs), and the smallest difference detectable with 80% power (α = 0.05, two-sided).
3. Ranks of the six decoders within each dataset by encoder-averaged Dice: Friedman test over the three datasets and the
   Nemenyi critical difference for K = 6, N = 3 (q = 2.850); ranks within the nine dataset–encoder blocks are descriptive.
4. All 15 decoder pairs within each of the nine blocks: t tests with the dataset's residual mean square (135 tests),
   Holm correction.
5. For EMCAD and G-CASCADE: difference-in-differences against U-Net (mean gain with the two transformer encoders minus the
   gain with ResNet-50; standard error √MS_E) and the same-width control (MiT-B2 minus PVTv2-B2; standard error
   √(4 MS_E / 3)); two-sided tests, Holm correction over the six contrasts of the two decoders.
6. Deep supervision versus single output (PVTv2-B2): run-level mean difference over the three seeds; image-level
   difference of seed-averaged Dice with a Wilcoxon signed-rank test (Holm over the six dataset × decoder comparisons)
   and a 95% percentile bootstrap interval (5,000 resamples, seed 20261228).
7. The four-decoder numbers of the article are recomputed from the same files as a check; they must reproduce the
   published values.

Nothing in the four-decoder analysis is changed by the extension.
