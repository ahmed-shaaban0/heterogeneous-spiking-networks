import math

import numpy as np
import torch

from hetsnn.data import STEPS, bin_spikes, split_validation
from hetsnn.model import DT, Population, RecurrentSNN, SpikeFn, rate_penalty, sample_tau
from hetsnn.train import evaluate, fit, time_warp


def test_binning_counts_every_spike_once():
    x = bin_spikes(np.array([0.001, 0.009, 0.011, 0.5, 3.0]), np.array([3, 3, 3, 10, 5]))
    assert x.shape == (STEPS, 700)
    assert x[0, 3] == 2 and x[1, 3] == 1 and x[50, 10] == 1
    assert x.sum() == 4  # the spike at 3 s lies outside the window


def test_membrane_matches_the_closed_form_solution():
    """A silent neuron driven by one input spike follows a difference of two exponentials."""
    net = RecurrentSNN(n_in=1, n_hidden=1, n_out=1, tau_mem=50.0, tau_syn=10.0)
    a, b = math.exp(-DT / 10), math.exp(-DT / 50)
    cur = mem = 0.0
    trace = []
    for t in range(20):
        cur = a * cur + (0.5 if t == 0 else 0.0)
        mem = b * mem + (1 - b) * cur
        trace.append(mem)
    exact = [0.5 * (1 - b) * (b ** (t + 1) - a ** (t + 1)) / (b - a) for t in range(20)]
    assert np.allclose(trace, exact)
    assert torch.allclose(net.alpha(), torch.tensor([a])) and torch.allclose(net.beta(), torch.tensor([b]))


def test_a_strong_input_makes_the_neuron_fire_and_reset():
    net = RecurrentSNN(n_in=1, n_hidden=1, n_out=1)
    with torch.no_grad():
        net.w_in.fill_(5.0)
        net.w_rec.zero_()
        _, s = net(torch.ones(1, 50, 1))
        _, quiet = net(torch.zeros(1, 50, 1))
    assert s.sum() > 5 and set(s.unique().tolist()) <= {0.0, 1.0}
    assert quiet.sum() == 0


def test_heterogeneous_time_constants_keep_the_mean():
    g = torch.Generator().manual_seed(0)
    tau = sample_tau(200_000, 20.0, True, g)
    assert abs(tau.mean().item() - 20) < 0.3
    assert abs(tau.std().item() - 20 / math.sqrt(3)) < 0.5  # Gamma with shape 3
    assert sample_tau(5, 20.0, False).eq(20).all()


def test_only_learned_conditions_train_the_time_constants():
    x = (torch.rand(4, 20, 700) < 0.05).float()
    for learn in (False, True):
        net = RecurrentSNN(learn_tau=learn)
        net(x)[0].sum().backward()
        assert (net.beta.log_tau.grad is not None) == learn


def test_every_condition_starts_from_the_same_weights():
    a, b = RecurrentSNN(heterogeneous=False, seed=3), RecurrentSNN(heterogeneous=True, seed=3)
    assert torch.equal(a.w_in, b.w_in) and torch.equal(a.w_rec, b.w_rec) and torch.equal(a.w_out, b.w_out)


def test_surrogate_gradient():
    u = torch.tensor([-0.1, 0.0, 0.1], requires_grad=True)
    y = SpikeFn.apply(u)
    y.sum().backward()
    assert y.tolist() == [0, 0, 1]
    side = 1 / (1 + SpikeFn.slope * 0.1) ** 2
    assert torch.allclose(u.grad, torch.tensor([side, 1.0, side]))


def test_rate_penalty_is_zero_inside_the_band():
    s = torch.zeros(1, 100, 2)
    s[0, ::20] = 1  # 5 % of the steps
    assert rate_penalty(s) == 0
    assert rate_penalty(torch.ones(1, 100, 2)) > 0 and rate_penalty(torch.zeros(1, 100, 2)) > 0


def test_time_warp():
    x = torch.zeros(1, 100, 1)
    x[0, 20] = 1
    assert time_warp(x, 1.0).equal(x)
    assert time_warp(x, 2.0)[0, 40:42, 0].tolist() == [1, 1]
    assert time_warp(x, 0.5)[0, 10, 0] == 1 and time_warp(x, 0.5)[0, 50:].sum() == 0


def test_validation_split_is_disjoint_and_complete():
    tr, va = split_validation(torch.zeros(1000))
    assert len(va) == 100 and sorted(torch.cat([tr, va]).tolist()) == list(range(1000))


def members():
    return [RecurrentSNN(seed=0), RecurrentSNN(seed=1, heterogeneous=True, learn_tau=True)]


def test_a_population_computes_the_same_as_its_members_alone():
    x = (torch.rand(2, 6, 30, 700) < 0.1).float()
    single = members()
    pop = Population(single)
    scores, spikes = pop(x)
    scores.pow(2).sum((1, 2)).sum().backward()
    for m, net in enumerate(single):
        out, s = net(x[m])
        out.pow(2).sum().backward()
        assert torch.allclose(scores[m], out, atol=1e-5) and torch.equal(spikes[m], s)
        assert torch.allclose(pop.w_in.grad[m], net.w_in.grad, rtol=1e-3, atol=1e-4)
        assert torch.allclose(pop.w_rec.grad[m], net.w_rec.grad, rtol=1e-3, atol=1e-4)


def test_clipping_is_per_member_and_keeps_fixed_time_constants_fixed():
    pop = Population(members())
    for p in pop.parameters():
        p.grad = torch.ones_like(p)
        p.grad[1] *= 1e-6
    pop.clip_gradients()
    assert pop.log_tau_mem.grad[0].abs().max() == 0  # member 0 has fixed time constants
    total = sum(p.grad[0].pow(2).sum() for p in pop.parameters()).sqrt()
    assert abs(total.item() - 1) < 1e-3
    assert torch.allclose(pop.log_tau_mem.grad[1], torch.full((128,), 1e-6))  # small gradients pass unchanged


def test_the_network_learns_a_toy_task():
    """Class = which half of the channels is active."""
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, 2, (512,), generator=g)
    p = torch.full((512, 1, 700), 0.01)
    p[y == 0, :, :350] = p[y == 1, :, 350:] = 0.15
    x = (torch.rand(512, 30, 700, generator=g) < p).to(torch.uint8)
    before = members()
    net, _ = fit(x, y, before, [0, 1], epochs=8, batch=64)
    assert min(evaluate(net, x, y)[0]) > 0.95
    assert torch.equal(net.log_tau_mem[0], before[0].beta.log_tau)
    assert not torch.equal(net.log_tau_mem[1], before[1].beta.log_tau)
