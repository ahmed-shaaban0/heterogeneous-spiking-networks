"""Recurrent spiking network with current-based leaky integrate-and-fire neurons.

Discrete-time dynamics, per hidden neuron i (dt = 10 ms):

    I[t] = alpha_i * I[t-1] + W x[t] + V s[t-1]
    U[t] = beta_i  * U[t-1] * (1 - s[t-1]) + (1 - beta_i) * I[t]
    s[t] = H(U[t] - 1)

alpha_i = exp(-dt / tau_syn_i) and beta_i = exp(-dt / tau_mem_i). The question of
this repository is what happens when tau_i differs across neurons, and when it is learned.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DT = 10.0  # ms
TAU_MIN, TAU_MAX = 3.0, 500.0


class SpikeFn(torch.autograd.Function):
    """Heaviside step forward, fast-sigmoid derivative backward (Zenke & Ganguli, 2018)."""

    slope = 2.5  # wide: chosen on validation data, steeper gradients trained worse

    @staticmethod
    def forward(ctx, u):
        ctx.save_for_backward(u)
        return (u > 0).to(u.dtype)

    @staticmethod
    def backward(ctx, grad):
        (u,) = ctx.saved_tensors
        return grad / (1 + SpikeFn.slope * u.abs()) ** 2


def sample_tau(n: int, mean: float, heterogeneous: bool, generator=None) -> torch.Tensor:
    """All equal to `mean`, or Gamma(shape 3) with the same mean, as in Perez-Nieves et al. (2021)."""
    if not heterogeneous:
        return torch.full((n,), float(mean))
    u = torch.rand(n, 3, generator=generator).clamp_min(1e-9)
    return (-u.log().sum(1) * mean / 3).clamp(TAU_MIN, TAU_MAX)  # a sum of 3 exponentials is Gamma(3)


class TimeConstant(nn.Module):
    """Per-neuron decay factor exp(-dt / tau), parameterised by log(tau) so that tau stays positive."""

    def __init__(self, tau: torch.Tensor, learn: bool):
        super().__init__()
        self.log_tau = nn.Parameter(tau.log(), requires_grad=learn)

    @property
    def tau(self):
        return self.log_tau.exp().clamp(TAU_MIN, TAU_MAX)

    def forward(self):
        return torch.exp(-DT / self.tau)


BETA_OUT = math.exp(-DT / 20.0)  # the readout integrates with a fixed 20 ms time constant in every condition


def simulate(w_in, w_rec, w_out, alpha, beta, x):
    """Run the network. x: [..., batch, time, n_in]. Leading dimensions index independent networks.

    Returns class scores [..., batch, n_out] and hidden spike trains [..., batch, time, hidden].
    """
    drive = torch.einsum("...btc,...hc->...bth", x, w_in)
    alpha, beta = alpha.unsqueeze(-2), beta.unsqueeze(-2)
    cur = mem = spk = torch.zeros_like(drive[..., 0, :])
    v = x.new_zeros(*drive.shape[:-2], w_out.shape[-2])
    spikes, trace = [], []
    for inp in drive.unbind(-2):
        cur = alpha * cur + inp + spk @ w_rec.mT
        mem = beta * mem * (1 - spk.detach()) + (1 - beta) * cur
        spk = SpikeFn.apply(mem - 1.0)
        v = BETA_OUT * v + (1 - BETA_OUT) * (spk @ w_out.mT)
        spikes.append(spk)
        trace.append(v)
    return torch.stack(trace, -2).amax(-2) * 10.0, torch.stack(spikes, -2)


class RecurrentSNN(nn.Module):
    def __init__(
        self,
        n_in=700,
        n_hidden=128,
        n_out=20,
        tau_mem=20.0,
        tau_syn=10.0,
        heterogeneous=False,
        learn_tau=False,
        seed=0,
    ):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.w_in = nn.Parameter(torch.randn(n_hidden, n_in, generator=gen) * 3 / math.sqrt(n_in))
        self.w_rec = nn.Parameter(torch.randn(n_hidden, n_hidden, generator=gen) * 0.5 / math.sqrt(n_hidden))
        self.w_out = nn.Parameter(torch.randn(n_out, n_hidden, generator=gen) / math.sqrt(n_hidden))
        self.alpha = TimeConstant(sample_tau(n_hidden, tau_syn, heterogeneous, gen), learn_tau)
        self.beta = TimeConstant(sample_tau(n_hidden, tau_mem, heterogeneous, gen), learn_tau)

    def forward(self, x):
        return simulate(self.w_in, self.w_rec, self.w_out, self.alpha(), self.beta(), x)


class Population(nn.Module):
    """Many independent networks trained side by side in one tensor program.

    The time loop costs the same for one small network as for twenty, so this is what makes
    a full seeds x conditions grid affordable. Nothing is shared between members.
    """

    def __init__(self, members: list[RecurrentSNN]):
        super().__init__()

        def stack(get):
            return nn.Parameter(torch.stack([get(m).detach() for m in members]))

        self.w_in, self.w_rec, self.w_out = (stack(lambda m, k=k: getattr(m, k)) for k in ("w_in", "w_rec", "w_out"))
        self.log_tau_syn, self.log_tau_mem = stack(lambda m: m.alpha.log_tau), stack(lambda m: m.beta.log_tau)
        learn = torch.tensor([float(m.alpha.log_tau.requires_grad) for m in members])
        self.register_buffer("learn", learn[:, None])  # 1 where the time constants of a member are trained

    def tau(self):
        return tuple(p.exp().clamp(TAU_MIN, TAU_MAX) for p in (self.log_tau_syn, self.log_tau_mem))

    def forward(self, x):
        """x: [members, batch, time, n_in]."""
        syn, mem = self.tau()
        return simulate(self.w_in, self.w_rec, self.w_out, torch.exp(-DT / syn), torch.exp(-DT / mem), x)

    @torch.no_grad()
    def clip_gradients(self, max_norm=1.0):
        """Per-member clipping to a total norm, with frozen time constants excluded."""
        for p in (self.log_tau_syn, self.log_tau_mem):
            p.grad *= self.learn
        grads = [p.grad for p in self.parameters()]
        norm = torch.stack([g.flatten(1).norm(dim=1) for g in grads]).norm(dim=0)
        scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
        for g in grads:
            g *= scale.view(-1, *([1] * (g.dim() - 1)))


class GRUClassifier(nn.Module):
    """Non-spiking reference with the same hidden size."""

    def __init__(self, n_in=700, n_hidden=128, n_out=20, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.gru = nn.GRU(n_in, n_hidden, batch_first=True)
        self.head = nn.Linear(n_hidden, n_out)

    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(h).amax(1)


def rate_penalty(spikes, upper=0.10, lower=0.005):
    """Zero while a neuron fires in 0.5 % to 10 % of the time steps (0.5 to 10 spikes/s at dt = 10 ms)."""
    rate = spikes.mean((-3, -2))
    return (F.relu(rate - upper).pow(2) + F.relu(lower - rate).pow(2)).sum(-1)
