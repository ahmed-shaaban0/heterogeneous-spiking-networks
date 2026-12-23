"""Training and evaluation loops."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from .model import GRUClassifier, Population, rate_penalty


def time_warp(x: torch.Tensor, factor: float) -> torch.Tensor:
    """Play the spike trains `factor` times slower (>1) or faster (<1), keeping the window length."""
    t = x.shape[1]
    src = (torch.arange(t, device=x.device) / factor).floor().long()
    out = x[:, src.clamp(max=t - 1)]
    return out * (src < t).view(1, -1, 1)


@torch.no_grad()
def evaluate(net: Population, x, y, batch=256, transform=None):
    """Accuracy and mean number of hidden spikes per trial, one value per member."""
    members = len(net.w_in)
    correct, spikes = torch.zeros(members), torch.zeros(members)
    for i in range(0, len(x), batch):
        xb = x[i : i + batch].float()
        if transform:
            xb = transform(xb)
        logits, s = net(xb.expand(members, *xb.shape))
        correct += (logits.argmax(-1) == y[i : i + batch]).sum(-1).cpu()
        spikes += s.sum((1, 2, 3)).cpu()
    return (correct / len(x)).tolist(), (spikes / len(x)).tolist()


@torch.no_grad()
def evaluate_gru(net, x, y, batch=512, transform=None):
    hits = 0
    for i in range(0, len(x), batch):
        xb = x[i : i + batch].float()
        hits += (net(transform(xb) if transform else xb).argmax(1) == y[i : i + batch]).sum().item()
    return hits / len(x)


class Batches:
    """Batch order and pitch augmentation for one seed. Members with the same seed see the same batches."""

    def __init__(self, n, batch, seed):
        self.n, self.batch, self.gen = n, batch, torch.Generator().manual_seed(seed)

    def epoch(self):
        perm = torch.randperm(self.n, generator=self.gen)
        for i in range(self.n // self.batch):
            # shift all channels of the batch by up to 20 units, a crude change of pitch
            yield perm[i * self.batch : (i + 1) * self.batch], int(torch.randint(-20, 21, (1,), generator=self.gen))


def fit(x, y, members, seeds, *, epochs=50, batch=256, lr=2e-3, tau_lr=2e-2, rate_reg=1.0, log=None):
    """Train all members at once. seeds[m] fixes the batches member m sees. Returns the population and curves."""
    net = Population(members).to(x.device)
    taus = [net.log_tau_syn, net.log_tau_mem]
    opt = torch.optim.AdamW(
        [
            dict(params=[net.w_in, net.w_rec, net.w_out], lr=lr, weight_decay=1e-4),
            dict(params=taus, lr=tau_lr, weight_decay=0.0),
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(x) // batch))
    unique = sorted(set(seeds))
    streams = [Batches(len(x), batch, s) for s in unique]
    row = torch.tensor([unique.index(s) for s in seeds], device=x.device)
    curve, t0 = [], time.time()
    for ep in range(epochs):
        hits, seen = torch.zeros(len(members), device=x.device), 0
        for parts in zip(*(s.epoch() for s in streams), strict=True):
            idx = torch.stack([p[0] for p in parts]).to(x.device)
            xb = torch.stack([torch.roll(x[i], shift, dims=2) for i, (_, shift) in zip(idx, parts, strict=True)])
            xb, yb = xb.float()[row], y[idx][row]
            logits, spikes = net(xb)
            loss = F.cross_entropy(logits.flatten(0, 1), yb.flatten(), reduction="none").view(yb.shape).mean(1)
            # members do not interact, so the gradient of the sum is each member's own gradient
            opt.zero_grad(set_to_none=True)
            (loss + rate_reg * rate_penalty(spikes)).sum().backward()
            net.clip_gradients()
            opt.step()
            sched.step()
            hits += (logits.argmax(-1) == yb).sum(1)
            seen += batch
        curve.append((hits / seen).tolist())
        if log and (ep % 5 == 4 or ep == 0):
            log(f"  epoch {ep + 1:3d} mean train acc {sum(curve[-1]) / len(members):.3f} ({time.time() - t0:.0f}s)")
    return net, curve


def fit_gru(x, y, *, epochs=50, batch=256, lr=2e-3, seed=0):
    net = GRUClassifier(seed=seed).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(x) // batch))
    stream = Batches(len(x), batch, seed)
    curve = []
    for _ in range(epochs):
        hits = seen = 0
        for idx, shift in stream.epoch():
            idx = idx.to(x.device)
            logits = net(torch.roll(x[idx], shift, dims=2).float())
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(logits, y[idx]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            hits += (logits.argmax(1) == y[idx]).sum().item()
            seen += batch
        curve.append(hits / seen)
    return net, curve
