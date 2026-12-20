GMACs recounted with corrected fvcore handles (see phdlab/efficiency.py); FPS as measured on Kaggle.

| Encoder   | Decoder   |   params_M |   decoder_params_M |   GMACs |   fps_fp32 |   fps_fp16 | gpu      |
|:----------|:----------|-----------:|-------------------:|--------:|-----------:|-----------:|:---------|
| ResNet-50 | U-Net     |     32.521 |              9.013 |  10.674 |     57.503 |    119.395 | Tesla T4 |
| ResNet-50 | FPN       |     26.116 |              2.608 |   7.829 |    101.586 |    114.242 | Tesla T4 |
| ResNet-50 | All-MLP   |     24.837 |              1.329 |   7.506 |     97.535 |    135.598 | Tesla T4 |
| ResNet-50 | PHD       |     27.437 |              3.929 |   7.177 |    104.052 |    110.199 | Tesla T4 |
| MiT-B2    | U-Net     |     27.477 |              3.281 |   7.131 |     60.604 |     47.622 | Tesla T4 |
| MiT-B2    | FPN       |     26.083 |              1.887 |   6.443 |     58.72  |     47.533 | Tesla T4 |
| MiT-B2    | All-MLP   |     24.722 |              0.526 |   5.578 |     62.711 |     50.141 | Tesla T4 |
| MiT-B2    | PHD       |     27.097 |              2.901 |   5.966 |     57.484 |     46.877 | Tesla T4 |
| PVTv2-B2  | U-Net     |     28.131 |              3.281 |   8.118 |     67.491 |     55.4   | Tesla T4 |
| PVTv2-B2  | FPN       |     26.737 |              1.887 |   7.429 |     67.961 |     53.559 | Tesla T4 |
| PVTv2-B2  | All-MLP   |     25.376 |              0.526 |   6.565 |     72.59  |     59.083 | Tesla T4 |
| PVTv2-B2  | PHD       |     27.751 |              2.901 |   6.953 |     66.885 |     53.644 | Tesla T4 |
