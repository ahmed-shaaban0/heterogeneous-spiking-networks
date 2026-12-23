"""Statistics and figures from results/. Writes results/statistics.json and assets/*.png."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hetsnn.style import AQUA, BLUE, INK, MAGENTA, MUTED, ORANGE, YELLOW, use  # noqa: E402

plt = use()
OUT = ROOT / "assets"
LABEL = {
    "hom_fixed": "Equal, fixed",
    "het_fixed": "Mixed, fixed",
    "hom_learned": "Equal, then learned",
    "het_learned": "Mixed, then learned",
    "gru": "GRU (not spiking)",
}
COLOR = dict(zip(LABEL, (ORANGE, AQUA, YELLOW, BLUE, MAGENTA)))
SNN = tuple(LABEL)[:4]
# the learning rate with the best validation accuracy, and the only one without a collapse on validation data
SETS = {"runs": "Learning rate 0.005 (best on validation)", "control_lr_0.001": "Learning rate 0.001 (control)"}
# seeds share their initial weights and batch order, so differences are paired by seed
PAIRS = {
    "mixed instead of equal, both fixed": ("het_fixed", "hom_fixed"),
    "learned instead of fixed, equal start": ("hom_learned", "hom_fixed"),
    "learned instead of fixed, mixed start": ("het_learned", "het_fixed"),
    "mixed instead of equal start, both learned": ("het_learned", "hom_learned"),
}


def load(folder):
    return [json.loads(p.read_text()) for p in sorted((ROOT / "results" / folder).glob("*.json"))]


def pick(runs, cond):
    return sorted((r for r in runs if r["cond"] == cond), key=lambda r: r["seed"])


def ci(v, n=10000):
    v = np.asarray(v, float)
    m = np.random.default_rng(0).choice(v, (n, len(v))).mean(1)
    return dict(zip(("mean", "lo", "hi"), (float(v.mean()), *map(float, np.quantile(m, (0.025, 0.975))))))


def collapses(run, drop=0.05):
    """Epochs in which training accuracy fell by more than 5 points."""
    return int(np.sum(np.diff(run["train_curve"]) < -drop))


def summary(runs):
    out = dict(conditions={}, differences={})
    for c in LABEL:
        r = pick(runs, c)
        if r:
            a = [x["accuracy"] for x in r]
            out["conditions"][c] = ci(a) | dict(
                std=float(np.std(a, ddof=1)),
                seeds=len(r),
                collapses=sum(map(collapses, r)),
                runs_with_collapse=sum(collapses(x) > 0 for x in r),
                final_train_accuracy=float(np.mean([x["train_curve"][-1] for x in r])),
                params=r[0]["params"],
                spikes=float(np.mean([x["spikes"] for x in r])) if "spikes" in r[0] else None,
                warp={k: float(np.mean([x["warp"][k] for x in r])) for k in r[0]["warp"]},
            )
    for name, (a, b) in PAIRS.items():
        a, b = ({r["seed"]: r["accuracy"] for r in pick(runs, c)} for c in (a, b))
        d = [a[s] - b[s] for s in a if s in b]
        if d:
            out["differences"][name] = ci(d) | dict(wins=int(np.sum(np.array(d) > 0)), n=len(d))
    return out


def learning_rates():
    """Mean validation accuracy and number of collapses per learning rate."""
    out = {}
    for d in sorted((ROOT / "results" / "validation").glob("lr_*")):
        r = load(f"validation/{d.name}")
        out[d.name[3:]] = dict(
            mean=float(np.mean([x["accuracy"] for x in r])),
            collapses=sum(map(collapses, r)),
            conditions={c: float(np.mean([x["accuracy"] for x in pick(r, c)])) for c in SNN},
        )
    return out


def accuracy(sets):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.2), sharex=True, sharey=True, layout="constrained")
    for ax, (key, runs) in zip(axes, sets.items()):
        for k, c in enumerate(LABEL):
            v = 100 * np.array([r["accuracy"] for r in pick(runs, c)])
            if not len(v):
                continue
            s, y = ci(v), -k
            ax.plot([s["lo"], s["hi"]], [y, y], color=COLOR[c], lw=6, alpha=0.35, solid_capstyle="round")
            ax.scatter(v, np.full(len(v), y), s=30, color=COLOR[c], edgecolor="white", lw=0.8, zorder=3)
            ax.plot(s["mean"], y, marker="|", ms=17, mew=2, color=INK, zorder=4)
            ax.text(1.0, y, f"{s['mean']:.1f} %", va="center", ha="right", transform=ax.get_yaxis_transform())
        ax.set(title=SETS[key], xlabel="Test accuracy (%)", ylim=(-len(LABEL) + 0.5, 0.5), xlim=(38, 98))
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([-k for k in range(len(LABEL))], LABEL.values())
    axes[0].tick_params(axis="y", colors=INK)
    fig.savefig(OUT / "accuracy.png")


def curves(sets):
    fig, axes = plt.subplots(2, 4, figsize=(11, 4.8), sharex=True, sharey=True, layout="constrained")
    for row, (key, runs) in zip(axes, sets.items()):
        for ax, c in zip(row, SNN):
            r = pick(runs, c)
            for x in r:
                ax.plot(range(1, len(x["train_curve"]) + 1), 100 * np.array(x["train_curve"]), color=COLOR[c], lw=1.2)
            n = sum(collapses(x) > 0 for x in r)
            ax.text(50, 3, f"{n} of {len(r)} runs collapse", ha="right", color=INK)
            if ax in axes[0]:
                ax.set_title(LABEL[c])
        row[0].set_ylabel(f"{SETS[key].split(' (')[0]}\ntraining accuracy (%)")
    axes[0, 0].set_ylim(0, 100)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.savefig(OUT / "training_curves.png")


def warp(sets):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharex=True, sharey=True, layout="constrained")
    for ax, (key, runs) in zip(axes, sets.items()):
        for c in LABEL:
            r = pick(runs, c)
            if r:
                w = sorted(r[0]["warp"], key=float)
                v = 100 * np.array([[x["warp"][k] for k in w] for x in r])
                ax.plot([float(k) for k in w], v.mean(0), color=COLOR[c], marker="o", ms=6, mec="white", label=LABEL[c])
        ax.set(title=SETS[key], xlabel="Playback time (0.6 = faster speech, 1.4 = slower)")
        ax.set_xticks([0.6, 0.8, 1.0, 1.2, 1.4])
    axes[0].set_ylabel("Test accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right center")
    fig.savefig(OUT / "time_warp.png")


def time_constants(runs):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), sharey=True, layout="constrained")
    bins = np.geomspace(3, 500, 30)
    for ax, key, title, start in zip(
        axes, ("tau_mem_final", "tau_syn_final"), ("Membrane time constant", "Synaptic time constant"), (80, 10)
    ):
        for c in ("hom_learned", "het_learned"):
            v = np.concatenate([r[key] for r in pick(runs, c)])
            share = np.full(len(v), 100 / len(v))
            ax.hist(v, bins, histtype="step", lw=2, color=COLOR[c], weights=share, label=LABEL[c])
        ax.axvline(start, color=MUTED, lw=1.5, ls=(0, (6, 4)))
        ax.text(start * 1.07, 0.97, f"start {start} ms", color=MUTED, va="top", transform=ax.get_xaxis_transform())
        ax.set_xscale("log")
        ax.set_xticks([3, 10, 30, 100, 300], ["3", "10", "30", "100", "300"])
        ax.minorticks_off()
        ax.set(xlabel="Time constant after training (ms)", title=title)
    axes[0].set_ylabel("Share of neurons (%)")
    axes[0].set_ylim(0, 14)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right center")
    fig.savefig(OUT / "time_constants.png")


def tau_sweep(val):
    fig, ax = plt.subplots(figsize=(6.2, 3.3), layout="constrained")
    for c in ("hom_fixed", "het_fixed"):
        pts = [(r["tau_mem"], 100 * r["accuracy"]) for r in pick(val, c)]
        taus = sorted({t for t, _ in pts})
        ax.scatter(*zip(*pts), s=22, color=COLOR[c], alpha=0.55, lw=0)
        ax.plot(taus, [np.mean([a for t, a in pts if t == k]) for k in taus], color=COLOR[c], label=LABEL[c])
    ax.set_xscale("log")
    ax.set_xticks(taus, [f"{t:g}" for t in taus])
    ax.minorticks_off()
    ax.set(xlabel="Mean membrane time constant (ms). Dots: 2 seeds", ylabel="Validation accuracy (%)")
    ax.legend(loc="lower center")
    fig.savefig(OUT / "tau_sweep.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    sets = {k: load(k) for k in SETS}
    st = {k: summary(r) for k, r in sets.items()} | dict(validation_learning_rate=learning_rates())
    (ROOT / "results" / "statistics.json").write_text(json.dumps(st, indent=1))
    accuracy(sets)
    curves(sets)
    warp(sets)
    time_constants(sets["runs"])
    tau_sweep(load("validation/tau"))
    print(json.dumps(st, indent=1))
