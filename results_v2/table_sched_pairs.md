Paired differences a - b at ρ = 0.9 over 20 seeds (fractions, not %). Holm-adjusted p.

| a | b | Metric | Diff (95% CI) | p (Holm) | TOST p (±1 pp) | a<b / a>b |
|---|---|---|---|---|---|---|
| QPA-M + Transformer | QPA-M + Mean | URLLC loss | -0.0381 ± 0.0072 | <0.001 | 1.000 | 20/0 |
| QPA-M + Transformer | QPA-M + EWMA | URLLC loss | -0.0008 ± 0.0005 | 0.024 | <0.001 | 16/4 |
| QPA-M + Transformer | QPA-M + Persistence | URLLC loss | -0.0003 ± 0.0005 | 0.779 | <0.001 | 13/7 |
| QPA-M + Transformer | QPA-M + AR(10) | URLLC loss | -0.0034 ± 0.0006 | <0.001 | <0.001 | 20/0 |
| QPA-M + Transformer | QPA-M + LSTM | URLLC loss | -0.0006 ± 0.0005 | 0.045 | <0.001 | 14/6 |
| QPA-M + Transformer | QPA-M + CNN-LSTM | URLLC loss | -0.0007 ± 0.0004 | 0.017 | <0.001 | 16/4 |
| QPA-M + Transformer | QPA-M + Bayes | URLLC loss | -0.0002 ± 0.0004 | 0.779 | <0.001 | 14/6 |
| QPA + Transformer | FP + Transformer | drop_ratio_URLLC | -0.0632 ± 0.0043 | <0.001 | — | 20/0 |
| QPA + Transformer | FP + Transformer | drop_ratio_mMTC | -0.6506 ± 0.0102 | <0.001 | — | 20/0 |
| QPA + Transformer | Reactive (queue only) | drop_ratio_URLLC | -0.3749 ± 0.0123 | <0.001 | — | 20/0 |
| QPA + Transformer | Reactive (queue only) | drop_ratio_mMTC | +0.0000 ± 0.0000 | 1.000 | — | 0/0 |
| QPA + Transformer | MaxWeight | drop_ratio_URLLC | -0.3702 ± 0.0116 | <0.001 | — | 20/0 |
| QPA + Transformer | MaxWeight | drop_ratio_mMTC | -0.0399 ± 0.0214 | 0.008 | — | 16/0 |
| QPA + Transformer | QPA-noQ + Transformer | drop_ratio_URLLC | +0.0177 ± 0.0019 | <0.001 | — | 0/20 |
| QPA + Transformer | QPA-noQ + Transformer | drop_ratio_mMTC | -0.0573 ± 0.0136 | <0.001 | — | 20/0 |
| QPA + Transformer | Need-prop + Transformer | drop_ratio_URLLC | -0.2902 ± 0.0145 | <0.001 | — | 20/0 |
| QPA + Transformer | Need-prop + Transformer | drop_ratio_mMTC | +0.0000 ± 0.0000 | 1.000 | — | 0/0 |
| QPA + Transformer | FP-norm + Transformer | drop_ratio_URLLC | +0.0260 ± 0.0034 | <0.001 | — | 0/20 |
| QPA + Transformer | FP-norm + Transformer | drop_ratio_mMTC | -0.3799 ± 0.0140 | <0.001 | — | 20/0 |
