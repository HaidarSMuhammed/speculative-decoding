"""Speculative decoding (Leviathan et al. 2023; Chen et al. 2023).

Invariant kept after every round, for the target and the draft model alike: the cache never holds
anything beyond seq[:-1]. Rolling back rejected tokens is therefore `truncate(len(seq) - 1)`, and
each model is next fed seq[model.length:].
"""
from dataclasses import dataclass, field

import torch


def probs(logits, temperature):
    return torch.softmax(logits.double() / temperature, -1)


def sample(p, gen):
    return int(torch.multinomial(p, 1, generator=gen))


def verify(logits, draft, q, temperature, gen):
    """Accept or reject one drafted token against the target logits. Returns (token, accepted).

    Sampling: accept x ~ q with probability min(1, p(x)/q(x)), otherwise draw from the normalised
    residual max(p - q, 0). `q=None` means the proposal was deterministic (a point mass on `draft`).
    """
    if temperature == 0:
        best = int(logits.argmax())
        return best, best == draft
    p = probs(logits, temperature)
    q_x = 1.0 if q is None else float(q[draft])
    if float(torch.rand((), generator=gen, dtype=torch.float64)) * q_x < float(p[draft]):
        return draft, True
    if q is None:
        residual = p.clone()
        residual[draft] = 0
    else:
        residual = (p - q).clamp(min=0)
    return sample(residual, gen), False


class DraftModelDrafter:
    def __init__(self, lm):
        self.lm = lm

    def reset(self):
        self.lm.reset()

    def propose(self, seq, k, temperature, gen):
        tokens, dists = [], []
        feed = seq[self.lm.length:]
        for _ in range(k):
            logits = self.lm.extend(feed)[-1]
            if temperature == 0:
                x, q = int(logits.argmax()), None
            else:
                q = probs(logits, temperature)
                x = sample(q, gen)
            tokens.append(x)
            dists.append(q)
            feed = [x]
        return tokens, dists

    def rollback(self, length):
        self.lm.truncate(length)


class LookupDrafter:
    """Prompt lookup: copy what followed the latest earlier occurrence of the trailing n-gram."""

    def __init__(self, max_n=3, min_n=1):
        self.max_n, self.min_n = max_n, min_n

    def reset(self):
        pass

    def propose(self, seq, k, temperature, gen):
        if k > 0:
            for n in range(min(self.max_n, len(seq) - 1), self.min_n - 1, -1):
                tail = seq[-n:]
                for end in range(len(seq) - 1, n - 1, -1):
                    if seq[end - n:end] == tail:
                        tokens = seq[end:end + k]
                        return tokens, [None] * len(tokens)
        return [], []

    def rollback(self, length):
        pass


class Fixed:
    def __init__(self, k):
        self.k = k

    def next_k(self):
        return self.k

    def observe(self, accepted):
        pass


def expected_tokens(alpha, k):
    """E[tokens per round] = 1 + alpha + ... + alpha^k for i.i.d. acceptance probability alpha."""
    return sum(alpha ** i for i in range(k + 1))


class Adaptive:
    """Picks k to maximise expected tokens per second under the running acceptance rate.

    A round with k drafts costs target_cost[k] (one target call on k+1 tokens) + k * draft_cost.
    """

    def __init__(self, target_cost, draft_cost, alpha=0.5, beta=0.1, probe_every=8):
        self.target_cost, self.draft_cost = target_cost, draft_cost
        self.alpha, self.beta, self.probe_every = alpha, beta, probe_every
        self.idle = 0

    def best_k(self):
        return max(range(len(self.target_cost)), key=lambda k: expected_tokens(self.alpha, k)
                   / (self.target_cost[k] + k * self.draft_cost))

    def next_k(self):
        k = self.best_k()
        self.idle = self.idle + 1 if k == 0 else 0
        # Without an occasional probe, k = 0 would freeze the acceptance estimate for ever.
        if self.idle >= self.probe_every:
            self.idle, k = 0, 1
        return k

    def observe(self, accepted):
        self.alpha += self.beta * (float(accepted) - self.alpha)


@dataclass
class Stats:
    generated: int = 0
    target_calls: int = 0
    drafted: int = 0
    tested: int = 0  # drafts actually compared: those after the first rejection are discarded unseen
    accepted: int = 0
    ks: list = field(default_factory=list)


def generate(target, prompt, max_new, drafter=None, controller=None, temperature=0.0, gen=None,
             eos=None):
    """Decode `max_new` tokens. Without a drafter this is plain cached autoregressive decoding."""
    target.reset()
    if drafter is not None:
        drafter.reset()
    seq, s = list(prompt), Stats()
    end = len(prompt) + max_new
    while len(seq) < end:
        draft, dists = [], []
        if drafter is not None:
            # A round can emit k+1 tokens, so never draft past the requested length.
            k = min(controller.next_k(), end - len(seq) - 1)
            draft, dists = drafter.propose(seq, k, temperature, gen)
            s.ks.append(len(draft))
        logits = target.extend(seq[target.length:] + draft, n_logits=len(draft) + 1)
        s.target_calls += 1
        s.drafted += len(draft)
        start = len(seq)
        for i, (x, q) in enumerate(zip(draft, dists)):
            token, ok = verify(logits[i], x, q, temperature, gen)
            seq.append(token)
            s.tested += 1
            s.accepted += ok
            controller.observe(ok)
            if not ok:
                break
        else:
            last = logits[len(draft)]
            seq.append(int(last.argmax()) if temperature == 0
                       else sample(probs(last, temperature), gen))
        target.truncate(len(seq) - 1)
        if drafter is not None:
            drafter.rollback(len(seq) - 1)
        if eos is not None and eos in seq[start:]:
            del seq[seq.index(eos, start) + 1:]
            break
    s.generated = len(seq) - len(prompt)
    return seq[len(prompt):], s
