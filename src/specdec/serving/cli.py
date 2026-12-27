"""Command line: load the models and serve them."""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Sequence
from typing import Any, cast

from ..cli import DEFAULT_DRAFT, DEFAULT_TARGET

MAX_K = 8


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="specdec-serve", description=__doc__)
    parser.add_argument("--target", default=DEFAULT_TARGET, help="target model (%(default)s)")
    parser.add_argument("--draft", default=DEFAULT_DRAFT, help="draft model (%(default)s)")
    parser.add_argument("--no-draft", action="store_true", help="only draft by copying")
    parser.add_argument("--host", default="127.0.0.1", help="address to bind (%(default)s)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-length", type=int, default=2048, help="prompt plus reply, in tokens")
    parser.add_argument("--max-queue", type=int, default=16, help="requests that may wait")
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds, waiting included")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eager", action="store_true", help="do not use CUDA graphs")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    import torch
    import uvicorn
    from transformers import AutoTokenizer

    from ..drafters import HybridDrafter, ModelDrafter, NgramDrafter
    from ..engine import SpeculativeEngine
    from ..hf import HFModel, step_ms
    from ..policy import AdaptiveK, FixedK
    from ..power import disable_power_throttling
    from .app import Settings, create_app
    from .worker import Worker

    api_key = os.environ.get("SPECDEC_API_KEY") or None
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("no CUDA GPU found; pass --device cpu")
    if args.host not in ("127.0.0.1", "::1", "localhost") and api_key is None:
        parser.error("set SPECDEC_API_KEY to serve on an address that others can reach")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    disable_power_throttling()
    tokenizer = AutoTokenizer.from_pretrained(args.target)

    class ChatCodec:
        def encode_chat(self, messages: list[dict[str, str]]) -> list[int]:
            ids = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_dict=False
            )
            return cast("list[int]", ids)

        def decode(self, tokens: Sequence[int]) -> str:
            return cast(str, tokenizer.decode(list(tokens), skip_special_tokens=True))

    def load(name: str) -> HFModel:
        graphs = args.device.startswith("cuda") and not args.eager
        return HFModel.load(
            name,
            dtype=getattr(torch, args.dtype),
            device=args.device,
            max_length=args.max_length,
            graph_tokens=MAX_K + 1 if graphs else 0,
        )

    target = load(args.target)

    def best_step_ms(model: HFModel) -> float:
        """The best of several tries: other programs can only make a step look slower."""
        return min(step_ms(model, 1, context=min(256, args.max_length // 2)) for _ in range(5))

    target_ms = best_step_ms(target)
    details: dict[str, Any] = {"target_step_ms": round(target_ms, 2)}

    def copier() -> NgramDrafter:
        return NgramDrafter(target.device)

    def engine(drafter: Any = None, policy: Any = None) -> SpeculativeEngine:
        return SpeculativeEngine(target, drafter, policy, reuse_prefix=True)

    # The target reads nine tokens about as fast as three, so copies are always long.
    engines = {"none": engine(), "copy": engine(copier(), FixedK(MAX_K))}
    default = "copy"
    if not args.no_draft:
        small = load(args.draft)
        draft_ms = best_step_ms(small)
        ratio = draft_ms / target_ms
        details |= {"draft": args.draft, "draft_step_ms": round(draft_ms, 2)}
        engines["model"] = engine(ModelDrafter(small), AdaptiveK(ratio, MAX_K))
        hybrid = HybridDrafter(
            copier(), ModelDrafter(small), AdaptiveK(0.0, MAX_K), AdaptiveK(ratio, MAX_K)
        )
        engines["hybrid"] = engine(hybrid, hybrid)
        default = "hybrid"

    eos = target.eos_ids | {tokenizer.eos_token_id}
    settings = Settings(
        model=args.target,
        max_length=args.max_length,
        default_mode=default,
        eos_ids=frozenset(eos),
        timeout_s=args.timeout,
        api_key=api_key,
        details=details,
    )
    worker = Worker(engines, args.max_queue)
    app = create_app(worker, ChatCodec(), settings)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="warning",
        access_log=False,
        timeout_graceful_shutdown=30,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
