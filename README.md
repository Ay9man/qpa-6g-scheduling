# QPA: Queue-Aware Predictive Bandwidth Allocation for Multi-Service 6G RAN

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25215029.svg)](https://doi.org/10.5281/zenodo.25215029)

Code and results for the paper *"Queue-Aware Predictive Bandwidth Allocation for Multi-Service 6G Radio Access: How Much Does the Forecaster Matter?"*

The code reproduces every number, table and figure in the paper:
- synthetic URLLC / eMBB / mMTC traffic;
- eight one-slot-ahead forecasters (Mean, EWMA, Persistence, AR(10), LSTM, CNN-LSTM, Transformer, and a known-model Bayes ceiling);
- the allocation rules (QPA, QPA-M, QPA-Mu, forecast-proportional, the ablation variants, Reactive, MaxWeight, Equal split, Oracle);
- a FIFO deadline-queue simulator;
- the statistics (20 seeds, paired 95% CIs, Holm correction, TOST equivalence tests).

## Files

| File | Purpose |
|---|---|
| `traffic.py` | Traffic generator (URLLC MMPP, eMBB trend + AR(1), mMTC Binomial with alarm storms) |
| `bayes.py` | Known-model (Bayes) one-step forecaster: forward filters with the true parameters |
| `models.py` | LSTM, CNN-LSTM, Transformer, training loop, AR(10) least-squares fit |
| `scheduler.py` | Allocation rules and the slot-level queue simulator |
| `run_seed.py` | One replication: generate traffic, train forecasters, run all policies and the κ sweeps |
| `run_all.py` | Runs seeds 0–19, five at a time; skips seeds that are already done |
| `bench_latency.py` | CPU inference latency: eager, TorchScript, and dynamic int8 |
| `aggregate_v2.py` | Builds all tables, statistics (`report.json`) and figures from `results_v2/` |
| `results_v2/` | Outputs of the 20-seed run used in the paper |

In `results_v2/`:
- `table_*.md` are the tables;
- `report.json` holds all paired tests;
- `latency.json` holds the latency results;
- `figures/` holds the figures (PNG + PDF);
- `seed_*/` holds the per-seed raw outputs. Model weights are included for seed 0 only (used by `bench_latency.py`). Other seeds re-train in `run_seed.py`.

## Reproduce

Tested with Python 3.10 on Windows 11, CPU only.

```bash
pip install -r requirements.txt
python run_all.py            # 20 seeds -> results_v2/ (about 2.5 h on an 8-core CPU)
python bench_latency.py      # run on an idle machine
python aggregate_v2.py       # tables, statistics and figures
```

Run one seed quickly (smoke test):

```bash
python run_seed.py --seed 0 --n 4000 --epochs 1 --out smoke
```

Results depend on the random seed only. Small differences in the neural results can appear across PyTorch versions and CPUs. The latency numbers depend on the machine; the paper used an AMD Ryzen 9 6900HS with PyTorch 2.11.

## Main settings

- 1 ms slots; 30,000 slots per seed; split 70/15/15 in time order.
- SNR 12 / 18 / 8 dB; delay budgets 0 / 50 / 200 slots; weights 3 / 2 / 1.
- Offered load ρ = 0.2 … 1.0.
- QPA-M margin κ = 2; κ sweep from 0 to 4 in steps of 0.25.

## License

CC BY 4.0. See `LICENSE`.
