### Sensitivity: image-level comparison with the baseline after 80 epochs without early stopping

| Weights | Configuration | Test group | n images | ΔDice (pp) | 95% CI (pp) | median Δ (pp) | improved (%) | worsened (%) | r_rb | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| best on validation | + FFE (re-implemented) | Seen | 162 | 0.108 | [-0.51, 0.84] | -0.0407 | 45.0617 | 54.9383 | -0.0988 | 0.2752 | 0.5504 |
| best on validation | + FFE (re-implemented) | Unseen | 636 | -0.2122 | [-0.90, 0.45] | 0.0351 | 52.8302 | 45.9119 | 0.0801 | 0.082 | 0.246 |
| best on validation | + FFE (re-implemented) | BKAI-IGH | 1000 | -0.18 | [-0.59, 0.24] | 0.0193 | 51.6 | 47.6 | 0.0336 | 0.3589 | 0.5504 |
| best on validation | + FFE (re-implemented) | PolypGen | 1411 | -0.4891 | [-0.82, -0.15] | -0.0139 | 47.5549 | 50.9568 | -0.0633 | 0.041 | 0.1642 |
| best on validation | + AFG-CS | Seen | 162 | -0.6326 | [-1.41, 0.08] | -0.1713 | 36.4198 | 63.5802 | -0.3138 | 0.0005 | 0.0043 |
| best on validation | + AFG-CS | Unseen | 636 | -1.9312 | [-2.68, -1.23] | -0.0831 | 44.9686 | 53.6164 | -0.1504 | 0.0011 | 0.0077 |
| best on validation | + AFG-CS | BKAI-IGH | 1000 | -0.807 | [-1.30, -0.32] | -0.022 | 47.3 | 52.1 | -0.1009 | 0.0059 | 0.0294 |
| best on validation | + AFG-CS | PolypGen | 1411 | -0.9471 | [-1.32, -0.59] | 0.0 | 49.185 | 49.5393 | -0.0966 | 0.0018 | 0.0108 |
| last epoch | + FFE (re-implemented) | Seen | 162 | 0.0955 | [-0.38, 0.59] | -0.0076 | 47.5309 | 52.4691 | -0.0339 | 0.7086 | 1.0 |
| last epoch | + FFE (re-implemented) | Unseen | 636 | -0.1067 | [-0.70, 0.48] | 0.0 | 49.5283 | 48.8994 | 0.0045 | 0.9221 | 1.0 |
| last epoch | + FFE (re-implemented) | BKAI-IGH | 1000 | -0.2257 | [-0.61, 0.15] | -0.0073 | 48.6 | 50.6 | -0.0163 | 0.6557 | 1.0 |
| last epoch | + FFE (re-implemented) | PolypGen | 1411 | -0.1098 | [-0.46, 0.24] | 0.0018 | 50.3898 | 48.1219 | -0.0008 | 0.9801 | 1.0 |
| last epoch | + AFG-CS | Seen | 162 | 0.1438 | [-0.41, 0.74] | 0.0182 | 51.8519 | 48.1481 | 0.0334 | 0.7123 | 1.0 |
| last epoch | + AFG-CS | Unseen | 636 | -0.6461 | [-1.19, -0.11] | -0.0158 | 47.327 | 50.9434 | -0.0499 | 0.2793 | 1.0 |
| last epoch | + AFG-CS | BKAI-IGH | 1000 | -0.1771 | [-0.56, 0.21] | -0.0308 | 46.5 | 52.7 | -0.0759 | 0.0384 | 0.3076 |
| last epoch | + AFG-CS | PolypGen | 1411 | -0.3774 | [-0.71, -0.05] | -0.0093 | 47.3423 | 51.1694 | -0.0338 | 0.2744 | 1.0 |
