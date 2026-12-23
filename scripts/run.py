r"""Train every condition with every seed and evaluate on the clean and the time-warped test set.

    python scripts/run.py --validate --cond hom_fixed het_fixed --tau-mem 10 20 40 80 160 --seeds 2 --epochs 30 \
        --out validation/tau
    python scripts/run.py --cond hom_fixed het_fixed hom_learned het_learned --seeds 10
    python scripts/run.py --cond hom_fixed het_fixed hom_learned het_learned --seeds 10 --lr 1e-3 --out control_lr_0.001
    python scripts/run.py --cond gru --seeds 5 --lr 2e-3

--validate scores on held-out training data, so model selection never touches the test set.
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hetsnn.data import download, load, split_validation  # noqa: E402
from hetsnn.model import RecurrentSNN, SpikeFn  # noqa: E402
from hetsnn.train import evaluate, evaluate_gru, fit, fit_gru, time_warp  # noqa: E402

CONDITIONS = {
    "hom_fixed": dict(heterogeneous=False, learn_tau=False),
    "het_fixed": dict(heterogeneous=True, learn_tau=False),
    "hom_learned": dict(heterogeneous=False, learn_tau=True),
    "het_learned": dict(heterogeneous=True, learn_tau=True),
}
WARPS = (0.6, 0.8, 1.0, 1.2, 1.4)


def save(folder, **r):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{r['cond']}_tau{r['tau_mem']:g}_s{r['seed']}.json").write_text(json.dumps(r))
    print(f"{r['cond']:<12} tau {r['tau_mem']:<4g} seed {r['seed']}: accuracy {r['accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cond", choices=[*CONDITIONS, "gru"], nargs="+", required=True)
    ap.add_argument("--tau-mem", type=float, nargs="+", default=[80.0], help="mean initial membrane time constant, ms")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--slope", type=float, default=SpikeFn.slope, help="surrogate gradient, smaller is wider")
    ap.add_argument("--out", help="folder under results/, default: runs or validation")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    args = ap.parse_args()
    SpikeFn.slope = args.slope

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    download(args.data)
    x, y, _ = load(args.data, "train")
    if args.validate:
        tr, va = split_validation(y)
        xe, ye, x, y = x[va], y[va], x[tr], y[tr]
    else:
        xe, ye, _ = load(args.data, "test")
    x, y, xe, ye = (v.to(dev) for v in (x, y, xe, ye))
    folder = ROOT / "results" / (args.out or ("validation" if args.validate else "runs"))
    warps = () if args.validate else WARPS

    if "gru" in args.cond:
        for seed in range(args.seeds):
            t0 = time.time()
            net, curve = fit_gru(x, y, epochs=args.epochs, lr=args.lr, seed=seed)
            warp = {str(w): evaluate_gru(net, xe, ye, transform=lambda b, w=w: time_warp(b, w)) for w in warps}
            save(
                folder,
                cond="gru",
                tau_mem=0.0,
                seed=seed,
                accuracy=evaluate_gru(net, xe, ye),
                warp=warp,
                train_curve=curve,
                params=sum(p.numel() for p in net.parameters()),
                epochs=args.epochs,
                seconds=time.time() - t0,
            )

    jobs = list(itertools.product([c for c in args.cond if c != "gru"], args.tau_mem, range(args.seeds)))
    if jobs:
        t0 = time.time()
        members = [RecurrentSNN(tau_mem=t, seed=s, **CONDITIONS[c]) for c, t, s in jobs]
        net, curve = fit(
            x, y, members, [s for *_, s in jobs], epochs=args.epochs, lr=args.lr, log=lambda m: print(m, flush=True)
        )
        acc, spikes = evaluate(net, xe, ye)
        warp = {str(w): evaluate(net, xe, ye, transform=lambda b, w=w: time_warp(b, w))[0] for w in warps}
        syn, mem = (t.tolist() for t in net.tau())
        for m, (c, t, s) in enumerate(jobs):
            save(
                folder,
                cond=c,
                tau_mem=t,
                seed=s,
                accuracy=acc[m],
                spikes=spikes[m],
                warp={k: v[m] for k, v in warp.items()},
                train_curve=[e[m] for e in curve],
                params=sum(p.numel() for p in members[m].parameters() if p.requires_grad),
                tau_mem_final=mem[m],
                tau_syn_final=syn[m],
                epochs=args.epochs,
                lr=args.lr,
                slope=args.slope,
                seconds=(time.time() - t0) / len(jobs),
            )
