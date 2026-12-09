| Model | Params | Epochs run (mean) | Train time s (mean ± CI) |
|---|---|---|---|
| AR(10) | 33 | 0.0 | 0.0 ± 0.0 |
| LSTM | 200,579 | 27.6 | 205.9 ± 20.9 |
| CNN-LSTM | 112,707 | 29.2 | 215.7 ± 166.2 |
| Transformer | 793,987 | 29.4 | 1417.6 ± 392.1 |

EWMA alpha chosen on validation (per class, mode over seeds): URLLC=0.7, eMBB=1.0, mMTC=0.5
