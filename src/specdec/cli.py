"""Command line: generate text and print what speculation did."""

from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from .drafters import Drafter
    from .policy import DraftPolicy

DEFAULT_TARGET = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_DRAFT = "Qwen/Qwen2.5-0.5B-Instruct"


def draft_length(value: str) -> int | None:
    if value == "auto":
        return None
    k = int(value)
    if k < 0:
        raise ValueError
    return k


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="specdec", description=__doc__)
    parser.add_argument("prompt", help="user message, or - to read it from stdin")
    parser.add_argument("--target", default=DEFAULT_TARGET, help="target model (%(default)s)")
    parser.add_argument("--draft", default=DEFAULT_DRAFT, help="draft model (%(default)s)")
    parser.add_argument("--drafter", choices=["model", "ngram", "none"], default="ngram")
    parser.add_argument(
        "-k", type=draft_length, default=4, help="draft tokens per round, or 'auto' (%(default)s)"
    )
    parser.add_argument("--cost-ratio", type=float, help="draft / target step time, for -k auto")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eager", action="store_true", help="do not use CUDA graphs")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Imported late so that --help and argument errors are instant.
    import torch
    from transformers import AutoTokenizer

    from .drafters import ModelDrafter, NgramDrafter
    from .engine import RequestStats, SpeculativeEngine
    from .hf import HFModel
    from .policy import AdaptiveK, FixedK
    from .power import disable_power_throttling
    from .sampling import SamplingParams

    try:
        params = SamplingParams(args.temperature, args.top_k, args.top_p)
    except ValueError as error:
        parser.error(str(error))
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("no CUDA GPU found; pass --device cpu")

    disable_power_throttling()
    text = sys.stdin.read() if args.prompt == "-" else args.prompt
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    prompt = cast(
        "list[int]",
        tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True, return_dict=False
        ),
    )

    def load(name: str, step_tokens: int) -> HFModel:
        dtype = getattr(torch, args.dtype)
        length = len(prompt) + args.max_new_tokens
        return HFModel.load(
            name,
            dtype=dtype,
            device=args.device,
            max_length=length,
            graph_tokens=step_tokens if use_graphs else 0,
        )

    use_graphs = args.device.startswith("cuda") and not args.eager
    longest_draft = 0 if args.drafter == "none" else 8 if args.k is None else args.k
    target = load(args.target, longest_draft + 1)
    drafter: Drafter | None = None
    if args.drafter == "model":
        drafter = ModelDrafter(load(args.draft, 2))
    elif args.drafter == "ngram":
        drafter = NgramDrafter(target.device)

    policy: DraftPolicy
    if drafter is None:
        policy = FixedK(0)
    elif args.k is not None:
        policy = FixedK(args.k)
    else:
        default_ratio = 0.5 if args.drafter == "model" else 0.02
        policy = AdaptiveK(default_ratio if args.cost_ratio is None else args.cost_ratio)

    engine = SpeculativeEngine(target, drafter, policy)
    stats = RequestStats()
    tokens: list[int] = []
    shown = ""
    eos = frozenset({tokenizer.eos_token_id})
    for chunk in engine.stream(
        prompt, args.max_new_tokens, params, eos_ids=eos, seed=args.seed, stats=stats
    ):
        tokens.extend(chunk)
        decoded = cast(str, tokenizer.decode(tokens, skip_special_tokens=True))
        # A character can span several tokens; hold it back until it is complete.
        if not decoded.endswith("\ufffd"):
            print(decoded[len(shown) :], end="", flush=True)
            shown = decoded
    print()
    print(
        f"{stats.new_tokens} tokens | {stats.decode_tokens_per_s:.1f} tok/s | "
        f"first token {stats.ttft_s * 1000:.0f} ms | "
        f"{stats.tokens_per_round:.2f} tokens/round | acceptance {stats.acceptance_rate:.0%}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
