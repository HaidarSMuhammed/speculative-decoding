"""When does speculative decoding pay off on CPU? Runs every method on every prompt."""
import argparse
import json
import math
import platform
import random
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompts import PROMPTS
from specdec import (Adaptive, CausalLM, DraftModelDrafter, Fixed, LookupDrafter, expected_tokens,
                     generate)
from visualise import charts

TARGET, DRAFT = "HuggingFaceTB/SmolLM2-360M", "HuggingFaceTB/SmolLM2-135M"
OUT = Path("results")


def load(name):
    # The checkpoints are stored in bfloat16, which is slow and less reproducible on this CPU path.
    return CausalLM(AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32))


def call_cost(lm, ctx_tokens, m, repeats):
    """Median seconds for one forward call on m new tokens after a cached context."""
    lm.reset()
    lm.extend(ctx_tokens)
    times = []
    for _ in range(repeats + 1):
        lm.truncate(len(ctx_tokens))
        t = time.perf_counter()
        lm.extend(ctx_tokens[:m], n_logits=m)
        times.append(time.perf_counter() - t)
    return statistics.median(times[1:])


def run_one(target, drafters, spec, ids, max_new, costs, seed):
    drafter_name, k, temperature = spec
    drafter = drafters.get(drafter_name)
    ctl = None
    if k == "adaptive":
        draft_cost = costs["draft_1"] if drafter_name == "model" else 0.0
        ctl = Adaptive(costs["target"], draft_cost)
    elif k:
        ctl = Fixed(k)
    gen = torch.Generator().manual_seed(seed)
    t = time.perf_counter()
    out, s = generate(target, ids, max_new, drafter, ctl, temperature, gen)
    return out, s, time.perf_counter() - t


def geomean(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def summarise(rows):
    """Per method and prompt category: pooled token counts, geometric mean of per-prompt speed-ups."""
    summary = {}
    for cat in [*PROMPTS, "all"]:
        sel = [r for r in rows if cat in (r["category"], "all")]
        for method in dict.fromkeys(r["method"] for r in sel):
            m = [r for r in sel if r["method"] == method]
            total = {k: sum(r[k] for r in m) for k in
                     ("generated", "target_calls", "drafted", "tested", "accepted", "seconds")}
            entry = {
                "prompts": len(m),
                "acceptance_rate": total["accepted"] / total["tested"] if total["tested"] else None,
                "tokens_per_target_call": total["generated"] / total["target_calls"],
                "mean_drafted_per_call": total["drafted"] / total["target_calls"],
                "tokens_per_second": total["generated"] / total["seconds"],
                "speedup": geomean([r["speedup"] for r in m]),
                "speedup_min": min(r["speedup"] for r in m),
                "speedup_max": max(r["speedup"] for r in m),
                "predicted_speedup": geomean([r["predicted_speedup"] for r in m]),
            }
            if m[0]["temperature"] == 0:
                entry["identical_to_baseline"] = sum(r["identical"] for r in m)
            summary.setdefault(cat, {})[method] = entry
    return summary


def modelled_seconds(rounds, drafter, costs):
    """Decode time implied by the call-cost table, given the draft length of every round."""
    draft = costs["draft_1"] if drafter == "model" else 0.0
    return sum(costs["target"][k] + k * draft for k in rounds)


def break_even(costs, ks):
    """Smallest i.i.d. acceptance rate at which k drafts beat plain decoding (None: never)."""
    out = {}
    for drafter, draft in (("model", costs["draft_1"]), ("lookup", 0.0)):
        for k in ks:
            need = (costs["target"][k] + k * draft) / costs["target"][0]
            lo, hi = 0.0, 1.0
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if expected_tokens(mid, k) > need else (mid, hi)
            out[f"{drafter}-k{k}"] = hi if expected_tokens(1.0, k) > need else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--prompts-per-category", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8, help="for the sampling runs")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-minutes", type=float, default=22,
                    help="stop before a round of prompts that would not fit")
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--draft", default=DRAFT)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.target)
    target, draft = load(a.target), load(a.draft)
    drafters = {"model": DraftModelDrafter(draft), "lookup": LookupDrafter()}

    probe = tok(PROMPTS["prose"][0] * 8).input_ids[:128]
    costs = {"target": [call_cost(target, probe, m, 15) for m in range(1, max(a.ks) + 2)],
             "draft_1": call_cost(draft, probe, 1, 15)}
    print("call cost ms: target", [round(1e3 * c, 1) for c in costs["target"]],
          "draft", round(1e3 * costs["draft_1"], 1), flush=True)

    specs = {}
    for d in drafters:
        for k in [*a.ks, "adaptive"]:
            specs[f"{d}-{k if k == 'adaptive' else f'k{k}'}"] = (d, k, 0.0)
    t = a.temperature
    specs.update({"sample-baseline": (None, 0, t), "sample-model-k4": ("model", 4, t),
                  "sample-model-adaptive": ("model", "adaptive", t),
                  "sample-lookup-k4": ("lookup", 4, t)})

    res = {"config": vars(a), "target": a.target, "draft": a.draft, "torch": torch.__version__,
           "machine": platform.processor(), "call_cost_seconds": costs, "rows": []}
    order, start = random.Random(a.seed), time.time()
    for i in range(a.prompts_per_category):
        # One prompt of every category per round, so a run cut short by the budget stays balanced.
        elapsed = time.time() - start
        if i and elapsed * (i + 1) / i > 60 * a.budget_minutes:
            print(f"time budget reached after {i} prompts per category", flush=True)
            break
        for cat in PROMPTS:
            ids = tok(PROMPTS[cat][i]).input_ids
            generate(target, ids, 2)  # warm up allocator and threads before timing
            # Baselines bracket the other runs, so slow drift in machine speed partly cancels.
            greedy_ref, _, t0 = run_one(target, drafters, (None, 0, 0.0), ids, a.max_new, costs, 0)
            names = list(specs)
            order.shuffle(names)
            runs = {n: run_one(target, drafters, specs[n], ids, a.max_new, costs, a.seed + i)
                    for n in names}
            _, s1, t1 = run_one(target, drafters, (None, 0, 0.0), ids, a.max_new, costs, 0)
            base = {0.0: (t0 + t1) / 2, t: runs["sample-baseline"][2]}
            runs["baseline"] = (greedy_ref, s1, base[0.0])
            for n, (out, s, sec) in runs.items():
                temperature = specs[n][2] if n in specs else 0.0
                rounds = s.ks or [0] * s.target_calls
                drafter = n.removeprefix("sample-").split("-")[0]
                modelled = modelled_seconds(rounds, drafter, costs)
                res["rows"].append({
                    "predicted_speedup": s.generated * costs["target"][0] / modelled,
                    "category": cat, "prompt": i, "method": n, "temperature": temperature,
                    "prompt_tokens": len(ids), "generated": s.generated,
                    "target_calls": s.target_calls, "drafted": s.drafted, "tested": s.tested,
                    "accepted": s.accepted, "seconds": sec, "speedup": base[temperature] / sec,
                    "identical": out == greedy_ref if temperature == 0 else None,
                    "mean_k": statistics.mean(s.ks) if s.ks else 0.0})
            res.setdefault("baseline_repeat_ratio", []).append(t1 / t0)
            res.setdefault("outputs", {})[f"{cat}/{i}"] = tok.decode(greedy_ref)
            res["summary"] = summarise(res["rows"])
            (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
            print(f"{cat} {i}: baseline {a.max_new / base[0.0]:.1f} tok/s | " + " ".join(
                f"{n}={base[0.0] / runs[n][2]:.2f}" for n in specs if specs[n][2] == 0)
                + f" | {time.time() - start:.0f}s", flush=True)

    res["break_even_acceptance"] = break_even(costs, a.ks)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
    charts(res)
    for n, e in res["summary"]["all"].items():
        print(f"{n:24s} speed-up {e['speedup']:.2f}  tok/call {e['tokens_per_target_call']:.2f}",
              flush=True)


if __name__ == "__main__":
    main()
