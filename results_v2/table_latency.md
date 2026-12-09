CPU: AMD Ryzen 9 6900HS with Radeon Graphics; PyTorch 2.11.0+cpu; int8 engine onednn

| Model | Variant | Threads | Median (µs) | p99 (µs) | Max abs. diff vs eager |
|---|---|---|---|---|---|
| LSTM | eager | 1 | 685 | 989 | 0.0e+00 |
| LSTM | torchscript | 1 | 422 | 793 | 0.0e+00 |
| LSTM | int8 | 1 | 1526 | 3010 | 1.0e-02 |
| LSTM | torchscript+int8 | 1 | 1329 | 2555 | 1.0e-02 |
| CNN-LSTM | eager | 1 | 522 | 797 | 0.0e+00 |
| CNN-LSTM | torchscript | 1 | 394 | 632 | 0.0e+00 |
| CNN-LSTM | int8 | 1 | 1073 | 1921 | 7.6e-03 |
| CNN-LSTM | torchscript+int8 | 1 | 814 | 1567 | 7.6e-03 |
| Transformer | eager | 1 | 1394 | 2221 | 0.0e+00 |
| Transformer | torchscript | 1 | 967 | 1878 | 0.0e+00 |
| Transformer | int8 | 1 | 2499 | 4232 | 2.0e-02 |
| Transformer | torchscript+int8 | 1 | 1211 | 2114 | 2.0e-02 |
| LSTM | eager | 4 | 556 | 740 | 0.0e+00 |
| LSTM | torchscript | 4 | 482 | 647 | 0.0e+00 |
| LSTM | int8 | 4 | 2046 | 2649 | 1.0e-02 |
| LSTM | torchscript+int8 | 4 | 1845 | 2484 | 1.0e-02 |
| CNN-LSTM | eager | 4 | 524 | 689 | 0.0e+00 |
| CNN-LSTM | torchscript | 4 | 409 | 547 | 0.0e+00 |
| CNN-LSTM | int8 | 4 | 1140 | 2036 | 7.6e-03 |
| CNN-LSTM | torchscript+int8 | 4 | 826 | 1306 | 7.6e-03 |
| Transformer | eager | 4 | 1450 | 2243 | 0.0e+00 |
| Transformer | torchscript | 4 | 950 | 1353 | 0.0e+00 |
| Transformer | int8 | 4 | 3090 | 3846 | 2.0e-02 |
| Transformer | torchscript+int8 | 4 | 1639 | 2810 | 2.0e-02 |
| AR(10) | numpy | 1 | 11 | 32 | 0.0e+00 |
| QPA decision | numpy | 1 | 12 | 39 | 0.0e+00 |
