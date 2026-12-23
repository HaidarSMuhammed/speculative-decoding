"""Rebuild every figure from results/metrics.json. No model weights are needed.

Greedy prompt lookup is fully determined by the prompt and the output tokens, so the hero animation
replays a measured run through the decoding engine with the recorded output standing in for the
target model, and checks the round counts against those in metrics.json.
"""
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from prompts import PROMPTS
from specdec import Fixed, LookupDrafter, generate
from specdec.style import AQUA, BG, BLUE, GREY, MUTED, ORANGE, TEXT, use

OUT = Path("results")
K = 8  # highest all-prompt mean among the lookup settings, picked after seeing the results
FPS, HOLD, W, H, S = 12.5, 1.5, 960, 640, 2
RED, CARD, EDGE = "#eb6263", "#161b22", "#262c36"
DRAFTERS = (("model", "draft model", AQUA), ("lookup", "prompt lookup", BLUE))


class ReplayLM:
    """Stands in for the target: position i predicts the recorded token i + 1."""

    def __init__(self, seq, vocab):
        self.seq, self.vocab, self.length = seq, vocab, 0

    def reset(self):
        self.length = 0

    def truncate(self, length):
        self.length = min(self.length, length)

    def extend(self, tokens, n_logits=1):
        self.length += len(tokens)
        logits = torch.zeros(n_logits, self.vocab)
        for row, i in enumerate(range(self.length - n_logits, self.length)):
            if i + 1 < len(self.seq):  # the last positions of a rejected draft are never read
                logits[row, self.seq[i + 1]] = 1
        return logits


class Recorder(Fixed):
    """Fixed-k controller and lookup drafter that keep what happened in every round."""

    def __init__(self, k):
        super().__init__(k)
        self.inner, self.rounds = LookupDrafter(), []

    def reset(self):
        pass

    def rollback(self, length):
        pass

    def propose(self, seq, k, temperature, gen):
        draft, dists = self.inner.propose(seq, k, temperature, gen)
        self.rounds.append({"draft": draft, "start": len(seq), "ok": []})
        return draft, dists

    def observe(self, accepted):
        self.rounds[-1]["ok"].append(bool(accepted))


def replay(tok, res, row):
    key = f"{row['category']}/{row['prompt']}"
    prompt = tok(PROMPTS[row["category"]][row["prompt"]]).input_ids
    output = tok(res["outputs"][key], add_special_tokens=False).input_ids
    rec = Recorder(int(row["method"].split("-k")[1]))
    got, s = generate(ReplayLM(prompt + output, len(tok)), prompt, len(output), rec, rec)
    same = got == output and all(
        getattr(s, f) == row[f] for f in ("generated", "target_calls", "drafted", "tested", "accepted"))
    for r, nxt in zip(rec.rounds, rec.rounds[1:] + [{"start": len(prompt + output)}]):
        r["end"] = nxt["start"] - len(prompt)
        r["start"] -= len(prompt)
    return same, prompt, output, rec.rounds


def pick_example(res):
    """The prompt whose speed-up is closest to the geometric mean over all prompts."""
    method = f"lookup-k{K}"
    mean = res["summary"]["all"][method]["speedup"]
    row = min((r for r in res["rows"] if r["method"] == method),
              key=lambda r: abs(r["speedup"] - mean))
    base = next(r for r in res["rows"] if r["method"] == "baseline"
                and (r["category"], r["prompt"]) == (row["category"], row["prompt"]))
    return row, base, row["seconds"] * row["speedup"]  # mean of the two baseline runs


def font(size, mono=False, bold=False):
    prop = font_manager.FontProperties(family="DejaVu Sans Mono" if mono else "DejaVu Sans",
                                       weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size * S)


class Canvas:
    def __init__(self):
        self.im = Image.new("RGB", (W * S, H * S), BG)
        self.d = ImageDraw.Draw(self.im)

    def text(self, x, y, s, colour=TEXT, size=13, **kw):
        self.d.text((x * S, y * S), s, fill=colour, font=font(size, **kw))
        return self.d.textlength(s, font=font(size, **kw)) / S

    def box(self, x, y, w, h, fill, outline=None):
        self.d.rounded_rectangle([x * S, y * S, (x + w) * S, (y + h) * S], 5 * S, fill=fill,
                                 outline=outline, width=S)


def visible(s):
    return s.replace("\n", "\u21b5").replace("\t", "\u2192").replace(" ", "\u00b7")


def write_stream(c, x0, y0, width, pieces):
    """Flow (token text, colour, highlight) pieces as monospace text, honouring newlines."""
    x, y, cw = x0, y0, c.d.textlength("m", font=font(12, mono=True)) / S
    for text, colour, mark in pieces:
        for j, part in enumerate(text.expandtabs(4).split("\n")):
            if j:
                x, y = x0, y + 16
            while part:
                room = int((x0 + width - x) / cw)
                if room <= 0:
                    x, y, room = x0, y + 16, int(width / cw)
                chunk, part = part[:room], part[room:]
                if mark and chunk.strip():
                    c.d.rectangle([x * S, (y - 1) * S, (x + len(chunk) * cw) * S - 1, (y + 14) * S], fill=mark)
                c.text(x, y, chunk, colour, 12, mono=True)
                x += len(chunk) * cw
    return y


def frame(data, t):
    c = Canvas()
    c.text(20, 12, "Same model, same 64 output tokens: greedy decoding with and without drafting",
           size=17, bold=True)
    c.text(20, 38, "SmolLM2-360M on a 4-core cloud CPU, replayed at measured speed", MUTED, 13)
    for x0, name, colour, total in ((20, "Plain cached decoding", ORANGE, data["base_s"]),
                                    (490, f"Prompt lookup, k = {K}", BLUE, data["spec_s"])):
        spec = colour == BLUE
        c.box(x0, 66, 450, 542, CARD, EDGE)
        c.d.rectangle([(x0 + 12) * S, 78 * S, (x0 + 16) * S, 96 * S], fill=colour)
        c.text(x0 + 24, 78, name, size=15, bold=True)
        if spec:
            done = [r for r, end in zip(data["rounds"], data["ends"]) if end <= t]
            n, calls = done[-1]["end"] if done else 0, len(done)
        else:
            n = calls = min(len(data["pieces"]), int(t / total * len(data["pieces"]) + 1e-9))
        stats = (("tokens", f"{n}"), ("target calls", f"{calls}"), ("seconds", f"{min(t, total):.1f}"))
        for i, (label, value) in enumerate(stats):
            c.text(x0 + 14 + 145 * i, 108, value, colour if t >= total else TEXT, 22, bold=True)
            c.text(x0 + 14 + 145 * i, 137, label, MUTED, 11)
        accepted = set()
        if spec:
            for r in done:
                accepted.update(range(r["start"], r["start"] + sum(r["ok"])))
        pieces = [(data["prompt"], MUTED, None)] + [
            (p, TEXT, "#1d4a80" if i in accepted else None) for i, p in enumerate(data["pieces"][:n])]
        write_stream(c, x0 + 14, 162, 424, pieces)
        if spec:
            draw_round(c, x0 + 14, 520, done[-1] if done else None, data)
        else:
            c.text(x0 + 14, 520, "One target call per token, nothing drafted.", MUTED, 12)
        if t >= total:
            c.text(x0 + 14, 584, f"finished in {total:.1f} s", colour, 13, bold=True)
    c.text(20, 617, f"Example: the prompt closest to the mean speed-up over 12 prompts "
                    f"({data['speedup']:.2f}x here, {data['mean']:.2f}x mean, "
                    f"range {data['lo']:.2f} to {data['hi']:.2f}).", MUTED, 12)
    return c.im


def draw_round(c, x, y, r, data):
    c.text(x, y, "Last draft:", MUTED, 12)
    key = x + 90
    for label, colour in (("accepted", BLUE), ("rejected", RED), ("discarded", GREY)):
        c.d.rectangle([key * S, (y + 3) * S, (key + 9) * S, (y + 12) * S], fill=colour)
        key += 14 + c.text(key + 13, y, label, MUTED, 11) + 14
    if r is None:
        return
    if not r["draft"]:
        c.text(x, y + 24, "no earlier match: nothing drafted", MUTED, 12)
    cx, cy, good = x, y + 22, sum(r["ok"])
    for i, token in enumerate(r["draft"]):
        label = visible(data["decode"](token))[:14]
        w = c.d.textlength(label, font=font(12, mono=True)) / S + 10
        if cx + w > x + 424:
            cx, cy = x, cy + 22
        fill = BLUE if i < good else RED if i < len(r["ok"]) else "#30363d"
        c.box(cx, cy, w, 18, fill)
        c.text(cx + 5, cy + 2, label, "#ffffff" if i < len(r["ok"]) else GREY, 12, mono=True)
        cx += w + 4


def hero(res, tok):
    row, base, base_s = pick_example(res)
    same, prompt, output, rounds = replay(tok, res, row)
    assert same, "replay does not reproduce the measured run"
    cost = [res["call_cost_seconds"]["target"][len(r["draft"])] for r in rounds]
    ends = [row["seconds"] * sum(cost[:i + 1]) / sum(cost) for i in range(len(cost))]
    decode = lambda i: tok.decode([i])
    data = {"prompt": tok.decode(prompt), "pieces": [decode(i) for i in output], "decode": decode,
            "rounds": rounds, "ends": ends, "base_s": base_s, "spec_s": row["seconds"],
            "speedup": row["speedup"], "mean": res["summary"]["all"][f"lookup-k{K}"]["speedup"],
            "lo": res["summary"]["all"][f"lookup-k{K}"]["speedup_min"],
            "hi": res["summary"]["all"][f"lookup-k{K}"]["speedup_max"]}
    ends[-1] = row["seconds"]
    shrink = lambda im: im.resize((W, H), Image.LANCZOS)
    times = [i / FPS for i in range(int(base_s * FPS) + 2)]
    frames = [shrink(frame(data, t)) for t in times]
    # One palette for all frames, built from samples spread over the run, and no dithering.
    sample = Image.new("RGB", (W, H * 5), BG)
    accents = (BLUE, ORANGE, RED, "#1d4a80", TEXT, MUTED)  # small areas would lose their hue
    for j, colour in enumerate(accents):
        sample.paste(colour, (j * W // 6, H * 4, (j + 1) * W // 6, H * 5))
    for j in range(4):
        sample.paste(frames[(len(frames) - 1) * (j + 1) // 4], (0, H * j))
    pal = sample.quantize(128, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    durations = [int(1000 / FPS)] * len(q)  # 80 ms, so playback is real time
    durations[-1] = int(HOLD * 1000)
    q[0].save(OUT / "hero.gif", save_all=True, append_images=q[1:], duration=durations, loop=0,
              optimize=True)
    mixed = [i for i, r in enumerate(rounds) if False in r["ok"] and ends[i] > 0.5 * row["seconds"]]
    best = max(mixed or range(len(rounds)), key=lambda i: sum(rounds[i]["ok"]))
    frame(data, ends[best] + 1e-6).save(OUT / "hero.png")
    print(f"hero: {row['category']}/{row['prompt']} speed-up {row['speedup']:.2f}, "
          f"{len(frames)} frames, {(OUT / 'hero.gif').stat().st_size / 1e6:.2f} MB", flush=True)


def speedup_chart(res):
    summary, ks = res["summary"], res["config"]["ks"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    for a, cat in zip(ax, PROMPTS):
        for drafter, label, c in DRAFTERS:
            a.plot(ks, [summary[cat][f"{drafter}-k{k}"]["speedup"] for k in ks], "o-", c=c,
                   label=f"{label}, fixed k")
            a.axhline(summary[cat][f"{drafter}-adaptive"]["speedup"], c=c, ls=":",
                      label=f"{label}, adaptive k")
        a.axhline(1, c=ORANGE, lw=1.2, label="plain decoding")
        a.set_title(cat)
        a.set_xscale("log", base=2)
        a.set_xticks(ks, [str(k) for k in ks])
        a.minorticks_off()
        a.set_xlabel("draft length k")
    ax[0].set_ylabel("wall-clock speed-up")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "speedup.png")
    plt.close(fig)


def cost_chart(res):
    cost = res["call_cost_seconds"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    m = range(1, len(cost["target"]) + 1)
    ratio = [c / cost["target"][0] for c in cost["target"]]
    draft = cost["draft_1"] / cost["target"][0]
    ax[0].plot(m, ratio, "o-", c=ORANGE)
    ax[0].axhline(draft, c=AQUA, ls="--")
    ax[0].text(2, 1.8, "target, m tokens", color=TEXT, ha="left", va="bottom")
    ax[0].text(9, draft + 0.04, "draft model, 1 token", color=TEXT, ha="right", va="bottom")
    ax[0].set(xlabel="tokens in one call (m)", ylim=(0, 2.1), xticks=list(m),
              title="Cost of a call (target, 1 token = 1)")
    hi = 1.05 * max(max(r["speedup"], r["predicted_speedup"]) for r in res["rows"])
    for drafter, label, c in DRAFTERS:
        pts = [r for r in res["rows"]
               if r["method"].startswith(drafter) and r["temperature"] == 0]
        ax[1].scatter([r["predicted_speedup"] for r in pts], [r["speedup"] for r in pts], c=c,
                      label=label, s=14, alpha=0.8, linewidths=0)
    ax[1].plot([0.4, hi], [0.4, hi], "--", c=GREY, lw=1)
    ax[1].set(xlabel="modelled from call costs and draft lengths", ylabel="measured",
              xlim=(0.4, hi), ylim=(0.4, hi), title="Speed-up, one point per run")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "cost_model.png")
    plt.close(fig)


def charts(res):
    use()
    speedup_chart(res)
    cost_chart(res)


def main():
    from transformers import AutoTokenizer
    res = json.loads((OUT / "metrics.json").read_text())
    tok = AutoTokenizer.from_pretrained(res["target"])
    charts(res)
    runs = [r for r in res["rows"] if r["method"].startswith("lookup-k") and r["temperature"] == 0]
    matched = sum(replay(tok, res, r)[0] for r in runs)
    print(f"replay reproduces the measured token counts in {matched}/{len(runs)} lookup runs")
    hero(res, tok)
    ratio = res["baseline_repeat_ratio"]
    print(f"baseline repeat ratio: median {statistics.median(ratio):.3f}, "
          f"range {min(ratio):.3f} to {max(ratio):.3f}")


if __name__ == "__main__":
    main()
