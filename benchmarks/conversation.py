"""Measure the time to first token over a conversation, with and without prefix reuse.

    python benchmarks/conversation.py --out benchmarks/results/conversation.json

Every turn sends the whole conversation again, as chat clients do. The user turns are fixed and
the model's own replies are added in between. Both settings run on the same loaded model.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from typing import Any

import torch
from transformers import AutoTokenizer

from prompts import PROMPTS
from specdec.engine import SpeculativeEngine
from specdec.hf import HFModel
from specdec.power import disable_power_throttling

TURNS = [
    PROMPTS["summary"][0],
    "Which facts did you leave out?",
    "Rewrite the summary for a ten year old.",
    PROMPTS["summary"][1],
    "Do the two texts have anything in common?",
    "Give each text a title.",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    disable_power_throttling()
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    target = HFModel.load(args.target, max_length=2048, graph_tokens=1)

    runs: list[dict[str, Any]] = []
    # Fixed replies, so that both settings read exactly the same prompts.
    replies: list[str] = []
    for number in range(-1, args.passes):  # Pass -1 writes the replies and warms up.
        for reuse in (False, True):
            engine = SpeculativeEngine(target, reuse_prefix=reuse)
            messages: list[dict[str, str]] = []
            for turn, text in enumerate(TURNS):
                messages.append({"role": "user", "content": text})
                ids = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, return_dict=False
                )
                done = engine.generate(ids, args.max_new_tokens, eos_ids=target.eos_ids)
                if len(replies) == turn:
                    replies.append(tokenizer.decode(done.tokens, skip_special_tokens=True))
                messages.append({"role": "assistant", "content": replies[turn]})
                if number >= 0:
                    runs.append(
                        {
                            "pass": number,
                            "reuse": reuse,
                            "turn": turn + 1,
                            "prompt_tokens": done.stats.prompt_tokens,
                            "cached_tokens": done.stats.cached_tokens,
                            "ttft_ms": done.stats.ttft_s * 1000,
                        }
                    )

    def of(turn: int, reuse: bool, key: str) -> float:
        return median(r[key] for r in runs if r["turn"] == turn and r["reuse"] == reuse)

    turns = [
        {
            "turn": turn,
            "prompt_tokens": of(turn, True, "prompt_tokens"),
            "cached_tokens": of(turn, True, "cached_tokens"),
            "ttft_ms": of(turn, False, "ttft_ms"),
            "ttft_ms_reuse": of(turn, True, "ttft_ms"),
        }
        for turn in range(1, len(TURNS) + 1)
    ]
    meta = {
        "target": args.target,
        "passes": args.passes,
        "gpu": torch.cuda.get_device_name(),
        "os": platform.system(),
        "torch": torch.__version__,
    }
    args.out.write_text(
        json.dumps({"meta": meta, "turns": turns, "runs": runs}, indent=1) + "\n", encoding="utf-8"
    )
    for row in turns:
        print(row)


if __name__ == "__main__":
    main()
