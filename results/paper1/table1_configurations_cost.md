GMACs recounted with corrected fvcore handles (see phdlab/efficiency.py); FPS as measured on Kaggle.

| Configuration                |   params_M |   decoder_params_M |   GMACs |   fps_fp32 |   fps_fp16 |   mem_fp16_MB | gpu      |
|:-----------------------------|-----------:|-------------------:|--------:|-----------:|-----------:|--------------:|:---------|
| PHDSeg (baseline)            |     27.097 |              2.901 |  11.69  |     57.685 |     45.981 |       187.162 | Tesla T4 |
| + FFE (re-implemented)       |     27.098 |              2.902 |  11.924 |     54.074 |     43.384 |       186.243 | Tesla T4 |
| + SHG (static, signed)       |     27.098 |              2.902 |  11.924 |     53.845 |     42.471 |       186.243 | Tesla T4 |
| + SE (control)               |     27.289 |              3.093 |  11.69  |     56.237 |     44.512 |       187.216 | Tesla T4 |
| + FCA (FcaNet)               |     27.289 |              3.093 |  11.691 |     56.065 |     43.955 |       187.408 | Tesla T4 |
| + AFG-C                      |     27.293 |              3.096 |  11.924 |     50.643 |     40.642 |       187.363 | Tesla T4 |
| + AFG-S                      |     27.098 |              2.902 |  11.928 |     50.154 |     37.775 |       186.26  | Tesla T4 |
| + AFG-CS                     |     27.294 |              3.098 |  11.928 |     47.221 |     38.382 |       187.385 | Tesla T4 |
| + AFG-CS unsigned            |     27.294 |              3.098 |  11.928 |     47.263 |     37.901 |       187.385 | Tesla T4 |
| PHDSeg (baseline) [PVTv2-B2] |     27.751 |              2.901 |  13.555 |     49.822 |     49.671 |       204.073 | Tesla T4 |
| + AFG-CS [PVTv2-B2]          |     27.948 |              3.098 |  13.794 |     47.105 |     44.107 |       204.984 | Tesla T4 |
