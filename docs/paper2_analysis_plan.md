# Paper 2: analysis plan written before the first training run

Extract of the manuscript draft `p2_before_kaggle.js` (last modified 2026-12-16 09:51, UTC+05:00), kept as written. The first Paper 2 training run started on the same day, after this file was saved. The plan was not registered with a third party.

## Statistical analysis (Section 3.6 of the draft)

The analysis was fixed before training. *Variance decomposition (RQ1).* The unit is the training run, summarised by its mean Dice over the test images. For each dataset we fit a two-way analysis of variance with encoder (3 levels) and decoder (4 levels) as crossed factors and three seeds per cell, so that the residual represents seed variation (36 runs, 24 residual degrees of freedom). We report Type II F tests, the share of the total sum of squares of each term (η²) and partial ω² [olejnik]. A pooled three-way analysis on Dice standardised within each dataset (108 runs) tests whether effects are consistent across datasets.

*Rankings (RQ1, RQ2).* For each of the nine dataset–encoder blocks the four decoders are ranked by seed-averaged Dice. We test the mean ranks with the Friedman test and compare them with the Nemenyi critical difference [demsar,friedman,nemenyi],

with k = 4 decoders, N = 9 blocks and α = 0.05. PHD is also compared with each other decoder at image level in every block, using the two-sided Wilcoxon signed-rank test on seed-averaged Dice [wilcoxon] with 95% bootstrap intervals [efron] and the matched-pairs rank-biserial correlation [kerby] (27 tests, Holm correction [holm]).

*Mismatch hypothesis (RQ2).* For image i and decoder d, let g_{i}^{e}(d) be the seed-averaged Dice of d minus that of U-Net with encoder e. The difference-in-differences

measures how much more decoder d gains over U-Net with a transformer encoder than with a convolutional one. The hypothesis predicts DiD > 0 for the projecting decoders FPN, All-MLP and PHD. We test the mean DiD with the Wilcoxon signed-rank test in each dataset (9 tests, Holm correction).

*Ablation (RQ3).* Each PHD variant is compared with the full decoder at image level, as above (14 tests, Holm correction). All statistics are computed with SciPy [scipy] and statsmodels [statsmodels].

Expectations derived from the PHDSeg paper, to be stated as such in the Discussion: (i) the encoder explains more variance than the decoder in every dataset; (ii) the decoder effect is significant in at least two of three datasets; (iii) DiD > 0 for PHD versus U-Net; (iv) removing the decoder-path projection (A1) lowers Dice. Do not change the tests after seeing the data.
