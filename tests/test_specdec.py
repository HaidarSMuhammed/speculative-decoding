import itertools

import pytest
import torch
from scipy.stats import chisquare
from transformers import LlamaConfig, LlamaForCausalLM

from specdec import (Adaptive, CausalLM, DraftModelDrafter, Fixed, LookupDrafter, TableLM,
                     expected_tokens, generate)
from specdec.cache import RollbackCache

V = 4


def tiny(seed):
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, initializer_range=0.5,
                      attn_implementation="sdpa")
    return CausalLM(LlamaForCausalLM(cfg).double())


PROMPT = [1, 5, 9, 2, 1, 5]


def test_rollback_matches_fresh_forward():
    lm = tiny(0)
    lm.cache = RollbackCache(2, capacity=4)  # small, to exercise buffer growth
    lm.extend([1, 2, 3])
    lm.extend([4, 5, 6, 7])
    lm.truncate(4)
    got = lm.extend([8, 9], n_logits=2)
    with torch.inference_mode():
        want = lm.model(torch.tensor([[1, 2, 3, 4, 8, 9]]), use_cache=False).logits[0, -2:]
    assert torch.allclose(got, want, atol=1e-10)


@pytest.mark.parametrize("k", [1, 3, 7])
def test_greedy_output_identical_to_baseline(k):
    target = tiny(0)
    base, _ = generate(target, PROMPT, 40)
    with torch.inference_mode():
        x = torch.tensor([PROMPT])
        for _ in range(40):
            x = torch.cat([x, target.model(x, use_cache=False).logits[:, -1:].argmax(-1)], 1)
    assert base == x[0, len(PROMPT):].tolist()
    for drafter in (DraftModelDrafter(tiny(1)), DraftModelDrafter(tiny(0)), LookupDrafter()):
        for ctl in (Fixed(k), Adaptive([1.0] * (k + 1), 0.1)):
            out, _ = generate(target, PROMPT, 40, drafter, ctl)
            assert out == base


def test_perfect_drafter_gets_k_plus_one_tokens_per_call():
    _, s = generate(tiny(0), PROMPT, 40, DraftModelDrafter(tiny(0)), Fixed(4))
    assert s.accepted == s.tested == s.drafted and s.target_calls == 8


def test_eos_stops_inside_a_drafted_block():
    target = tiny(0)
    base, _ = generate(target, PROMPT, 30)
    eos = base[6]
    out, _ = generate(target, PROMPT, 30, DraftModelDrafter(tiny(0)), Fixed(5), eos=eos)
    assert out == base[:base.index(eos) + 1]


def markov(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(V, V, V, generator=g, dtype=torch.float64)


def exact_joint(table, prompt, n, temperature):
    out = []
    for path in itertools.product(range(V), repeat=n):
        seq, p = list(prompt), 1.0
        for x in path:
            p *= float(torch.softmax(table[seq[-2], seq[-1]] / temperature, -1)[x])
            seq.append(x)
        out.append(p)
    return torch.tensor(out, dtype=torch.float64)


def chi_square_p(counts, expected):
    """Pearson test with the rarest outcomes pooled so that every expected count is at least 5."""
    order = expected.argsort()
    counts, expected = counts[order], expected[order]
    n = int((expected < 5).sum())
    if n:
        n = max(n, int((expected.cumsum(0) < 5).sum()) + 1)
        counts = torch.cat([counts[:n].sum().view(1), counts[n:]])
        expected = torch.cat([expected[:n].sum().view(1), expected[n:]])
    return chisquare(counts.numpy(), expected.numpy()).pvalue


def frequencies(drafter, ctl, prompt, n, trials, temperature, table):
    target, gen = TableLM(table), torch.Generator().manual_seed(0)
    counts = torch.zeros(V ** n, dtype=torch.float64)
    for _ in range(trials):
        out, _ = generate(target, prompt, n, drafter, ctl, temperature, gen)
        counts[sum(x * V ** (n - 1 - i) for i, x in enumerate(out))] += 1
    return counts


@pytest.mark.parametrize("name", ["draft-model", "lookup", "adaptive"])
def test_rejection_sampler_reproduces_target_distribution(name):
    table, prompt, n, trials, t = markov(0), [0, 1, 2, 3, 0, 1], 3, 8000, 0.8
    drafter = LookupDrafter() if name == "lookup" else DraftModelDrafter(TableLM(markov(1)))
    ctl = Adaptive([1.0] * 3, 0.05) if name == "adaptive" else Fixed(2)
    counts = frequencies(drafter, ctl, prompt, n, trials, t, table)
    expected = exact_joint(table, prompt, n, t) * trials
    assert chi_square_p(counts, expected) > 1e-3
    assert 0.5 * (counts - expected).abs().sum() / trials < 0.05


def test_the_statistical_test_can_fail():
    """Control: emitting the draft distribution instead of the target's must be detected."""
    table, prompt, n, trials = markov(0), [0, 1, 2, 3, 0, 1], 3, 5000
    counts = frequencies(None, None, prompt, n, trials, 1.0, markov(1))
    expected = exact_joint(table, prompt, n, 1.0) * trials
    assert chi_square_p(counts, expected) < 1e-6


def test_adaptive_controller():
    assert expected_tokens(1.0, 4) == 5 and expected_tokens(0.0, 4) == 1
    flat = Adaptive([1.0] * 9, 0.0, alpha=0.9)
    assert flat.best_k() == 8
    dear = Adaptive([1.0] * 9, 2.0, alpha=0.3)
    assert dear.best_k() == 0
    ks = [dear.next_k() for _ in range(16)]
    assert ks.count(1) == 2 and ks.count(0) == 14
    for _ in range(100):
        dear.observe(True)
    assert dear.alpha > 0.99
