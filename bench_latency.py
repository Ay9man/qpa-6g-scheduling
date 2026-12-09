"""CPU inference latency (batch 1, one 10-slot window) for each forecaster and for the QPA decision.

Variants: eager PyTorch, TorchScript (traced + frozen), and TorchScript of a dynamically
int8-quantized model (Linear/LSTM weights). Run on an otherwise idle machine.
"""
import json
import platform
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from models import NETS, fit_ar, predict_ar
from scheduler import demand_matching
from traffic import generate

RES = Path('results_v2')
WEIGHTS = RES / 'seed_0'
REPS, WARM = 3000, 300


def cpu_name():
    try:
        out = subprocess.run(['powershell', '-NoProfile', '-Command',
                              '(Get-CimInstance Win32_Processor).Name'],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return out or platform.processor()
    except Exception:
        return platform.processor()


def timeit(fn):
    for _ in range(WARM):
        fn()
    t = np.empty(REPS)
    for k in range(REPS):
        t0 = time.perf_counter()
        fn()
        t[k] = time.perf_counter() - t0
    t *= 1e6
    return dict(median_us=float(np.median(t)), p99_us=float(np.percentile(t, 99)))


def main():
    torch.backends.quantized.engine = 'onednn' if 'onednn' in torch.backends.quantized.supported_engines \
        else torch.backends.quantized.supported_engines[-1]
    rows = []
    x = torch.randn(1, 10, 3)
    for threads in (1, 4):
        torch.set_num_threads(threads)
        for name, cls in NETS.items():
            net = cls()
            net.load_state_dict(torch.load(WEIGHTS / f'{name}.pt'))
            net.eval()
            q = torch.ao.quantization.quantize_dynamic(net, {torch.nn.Linear, torch.nn.LSTM},
                                                       dtype=torch.qint8)
            with torch.inference_mode():
                ts = torch.jit.freeze(torch.jit.trace(net, x))
                ref = net(x)
                variants = {'eager': net, 'torchscript': ts, 'int8': q}
                torch.backends.mha.set_fastpath_enabled(False)  # fast path rejects int8 weights
                try:
                    variants['torchscript+int8'] = torch.jit.trace(q, x)
                except Exception:
                    pass  # traced dynamic-int8 Transformer layers are not supported
                for var, m in variants.items():
                    torch.backends.mha.set_fastpath_enabled('int8' not in var)
                    err = float((m(x) - ref).abs().max())
                    r = timeit(lambda: m(x))
                    rows.append(dict(model=name, variant=var, threads=threads, max_abs_diff=err, **r))
                    print(rows[-1], flush=True)
    # Linear AR(10) predictor and the QPA decision itself (numpy, single thread).
    a = generate(30000, 0)
    coefs = fit_ar(a[:21000], 10)
    w = a[100:110][None]
    rows.append(dict(model='AR(10)', variant='numpy', threads=1, max_abs_diff=0.,
                     **timeit(lambda: predict_ar(coefs, w))))
    pred, qv = a[200], a[201]
    rows.append(dict(model='QPA decision', variant='numpy', threads=1, max_abs_diff=0.,
                     **timeit(lambda: demand_matching(pred, qv, 1e8))))
    for r in rows[-2:]:
        print(r)
    info = dict(cpu=cpu_name(), torch=torch.__version__, python=platform.python_version(),
                quant_engine=torch.backends.quantized.engine, os=platform.platform())
    print(info)
    (RES / 'latency.json').write_text(json.dumps(dict(info=info, rows=rows), indent=1))


if __name__ == '__main__':
    main()
