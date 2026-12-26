"""Measure plain and speculative decoding on one GPU and write a results file.

    python benchmarks/run.py --out benchmarks/results/fp16.json

Greedy decoding, one request at a time. Every configuration runs once per pass and passes are
interleaved, so slow drift (a laptop GPU heating up) hits all configurations alike.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Callable
from pathlib import Path
from statistics import median
from typing import Any

import torch
import transformers
from transformers import AutoTokenizer

from prompts import PROMPTS
from specdec.drafters import Drafter, ModelDrafter, NgramDrafter
from specdec.engine import SpeculativeEngine
from specdec.hf import HFModel
from specdec.policy import AdaptiveK, DraftPolicy, FixedK, predicted_speedup
from specdec.power import disable_power_throttling

KS = [2, 4, 8]


def step_ms(model: HFModel, tokens: int, repeats: int = 30) -> float:
    """Median time to push ``tokens`` tokens through a model with 256 cached tokens."""
    ids = torch.randint(0, 1000, (256 + tokens,), device=model.device)
    model.rollback(0)
    model.forward(ids[:256], keep=1)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.forward(ids[256:], keep=tokens).argmax(-1).tolist()  # tolist() waits for the GPU
        times.append(time.perf_counter() - start)
        model.rollback(256)
    model.rollback(0)
    return median(times[5:]) * 1000


def first_difference(a: list[int], b: list[int]) -> int | None:
    if a == b:
        return None
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--draft", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--eager", action="store_true", help="do not use CUDA graphs")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    disable_power_throttling()
    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    mib = 2**20
    options = {"dtype": dtype, "max_length": 1024, "graph_tokens": 0 if args.eager else 9}
    target = HFModel.load(args.target, **options)
    target_mib = torch.cuda.memory_allocated() / mib
    draft = HFModel.load(args.draft, **options)
    draft_mib = torch.cuda.memory_allocated() / mib - target_mib

    for model in (target, draft):  # warm up: allocator, kernels, clocks
        for n in (1, 9):
            step_ms(model, n)
    steps = {
        "target_ms": {n: step_ms(target, n) for n in (1, 3, 5, 9)},
        "draft_ms": {1: step_ms(draft, 1)},
    }
    ratio = steps["draft_ms"][1] / steps["target_ms"][1]
    print("step times", steps, f"cost ratio {ratio:.2f}", flush=True)

    # name -> (drafter, policy factory, cost ratio used for the prediction)
    Config = tuple[Drafter | None, Callable[[], DraftPolicy], float]
    model_drafter, ngram = ModelDrafter(draft), NgramDrafter(target.device)
    configs: dict[str, Config] = {"baseline": (None, lambda: FixedK(0), 0.0)}
    for name, drafter, cost in (("model", model_drafter, ratio), ("ngram", ngram, 0.0)):
        for k in KS:
            configs[f"{name}-k{k}"] = (drafter, lambda k=k: FixedK(k), cost)
        # A lookup is nearly free, but not quite: 0.02 stops drafting when nothing matches.
        auto = max(cost, 0.02)
        configs[f"{name}-auto"] = (drafter, lambda c=auto: AdaptiveK(c), cost)

    eos = frozenset({tokenizer.eos_token_id})
    runs: list[dict[str, Any]] = []
    reference: dict[tuple[str, int], list[int]] = {}
    for number in range(args.passes):
        for workload, prompts in PROMPTS.items():
            for index, text in enumerate(prompts):
                ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    add_generation_prompt=True,
                    return_dict=False,
                )
                for name, (drafter, make_policy, _) in configs.items():
                    torch.cuda.reset_peak_memory_stats()
                    engine = SpeculativeEngine(target, drafter, make_policy())
                    done = engine.generate(ids, args.max_new_tokens, eos_ids=eos)
                    stats = done.stats
                    expected = reference.setdefault((workload, index), done.tokens)
                    runs.append(
                        {
                            "pass": number,
                            "workload": workload,
                            "prompt": index,
                            "config": name,
                            "prompt_tokens": stats.prompt_tokens,
                            "new_tokens": stats.new_tokens,
                            "rounds": stats.rounds,
                            "drafted": stats.drafted,
                            "accepted": stats.accepted,
                            "judged": stats.judged,
                            "ttft_ms": stats.ttft_s * 1000,
                            "tokens_per_s": stats.decode_tokens_per_s,
                            "peak_mib": torch.cuda.max_memory_allocated() / mib,
                            "first_difference": first_difference(done.tokens, expected),
                        }
                    )
        print(f"pass {number + 1}/{args.passes} done", flush=True)

    result = {
        "meta": {
            "target": args.target,
            "draft": args.draft,
            "dtype": args.dtype,
            "max_new_tokens": args.max_new_tokens,
            "passes": args.passes,
            "cuda_graphs": not args.eager,
            "gpu": torch.cuda.get_device_name(),
            "os": platform.system(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "target_mib": target_mib,
            "draft_mib": draft_mib,
        },
        "steps": steps,
        "summary": summarise(runs, {n: c for n, (_, _, c) in configs.items()}),
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


def summarise(runs: list[dict[str, Any]], costs: dict[str, float]) -> list[dict[str, Any]]:
    """One row per workload and configuration."""
    speeds: dict[tuple[str, int, str], float] = {}
    for key in {(r["workload"], r["prompt"], r["config"]) for r in runs}:
        speeds[key] = median(
            r["tokens_per_s"] for r in runs if (r["workload"], r["prompt"], r["config"]) == key
        )
    rows = []
    for workload in PROMPTS:
        for config, cost in costs.items():
            mine = [r for r in runs if r["workload"] == workload and r["config"] == config]
            prompts = sorted({r["prompt"] for r in mine})
            drafted, judged = sum(r["drafted"] for r in mine), sum(r["judged"] for r in mine)
            accepted = sum(r["accepted"] for r in mine)
            k = config.partition("-k")[2]
            row = {
                "workload": workload,
                "config": config,
                "tokens_per_s": sum(speeds[workload, p, config] for p in prompts) / len(prompts),
                "speedup": sum(
                    speeds[workload, p, config] / speeds[workload, p, "baseline"] for p in prompts
                )
                / len(prompts),
                "acceptance": accepted / drafted if drafted else None,
                "token_acceptance": accepted / judged if judged else None,
                "ttft_ms": median(r["ttft_ms"] for r in mine),
                "peak_mib": max(r["peak_mib"] for r in mine),
                "diverged": sum(r["first_difference"] is not None for r in mine if r["pass"] == 0),
                "prompts": len(prompts),
            }
            # The n-gram drafter often proposes nothing, which the model does not cover.
            if config.startswith("model-k") and judged:
                row["predicted_speedup"] = predicted_speedup(accepted / judged, int(k), cost)
            rows.append(row)
    return rows


if __name__ == "__main__":
    main()
