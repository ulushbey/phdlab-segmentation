### Table 5. Static vs input-conditioned gain, sign, gate form and cut-off (Dice)

| Variant | Gain | Sign | τ | Seen | Unseen | External | seeds |
|---|---|---|---|---|---|---|---|
| PHDSeg (baseline) | – | – | – | 0.921 ± 0.001 | 0.826 ± 0.006 | 0.838 ± 0.003 | 3 |
| + FFE (re-implemented) | static | + only | 0.25 | 0.912 ± 0.002 | 0.822 ± 0.005 | 0.835 ± 0.002 | 3 |
| + SHG (static, signed) | static | ± | 0.25 | 0.916 ± 0.003 | 0.818 ± 0.013 | 0.839 ± 0.003 | 3 |
| + AFG-CS unsigned | input (C+S) | + only | 0.25 | 0.917 ± 0.003 | 0.818 ± 0.005 | 0.836 ± 0.006 | 3 |
| + AFG-CS (tau=0.125) | input (C+S) | ± | 0.125 | 0.919 ± 0.004 | 0.814 ± 0.002 | 0.829 ± 0.007 | 3 |
| + AFG-CS | input (C+S) | ± | 0.25 | 0.911 ± 0.009 | 0.811 ± 0.009 | 0.830 ± 0.008 | 3 |
| + AFG-CS (tau=0.5) | input (C+S) | ± | 0.5 | 0.917 ± 0.006 | 0.822 ± 0.007 | 0.833 ± 0.003 | 3 |
| + AFG-C | input (C) | ± | 0.25 | 0.908 ± 0.002 | 0.806 ± 0.021 | 0.829 ± 0.011 | 3 |
| + AFG-S | input (S) | ± | 0.25 | 0.915 ± 0.004 | 0.819 ± 0.005 | 0.834 ± 0.002 | 3 |
