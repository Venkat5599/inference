"""Runs Hugging Face causal language models behind the ``CausalModel`` protocol."""

from __future__ import annotations

import time
from dataclasses import dataclass
from statistics import median
from typing import Any

import torch
from torch import Tensor
from transformers import AutoModelForCausalLM, PreTrainedModel
from transformers.cache_utils import Cache, DynamicLayer


class PreallocatedLayer(DynamicLayer):
    """One layer's keys and values in fixed buffers.

    The stock ``DynamicLayer`` concatenates, which copies the whole cache for every token.
    Here an append writes in place, and a rollback only moves ``used`` back: later writes
    cover the stale entries and no read goes past ``used``.

    While ``positions`` is set, shapes no longer depend on ``used``: writes go to those
    positions and the whole buffer is returned, so the caller has to mask the unused part.
    """

    def __init__(self, capacity: int) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        self.capacity = capacity
        self.used = 0
        self.positions: Tensor | None = None

    def lazy_initialization(self, key_states: Tensor, value_states: Tensor) -> None:
        def buffer(like: Tensor) -> Tensor:
            batch, heads, _, dim = like.shape
            # Zeros, because a NaN would get through the attention mask.
            return torch.zeros(
                batch, heads, self.capacity, dim, dtype=like.dtype, device=like.device
            )

        self.device = key_states.device
        self.keys, self.values = buffer(key_states), buffer(value_states)
        self.is_initialized = True

    def update(
        self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any
    ) -> tuple[Tensor, Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        assert self.keys is not None and self.values is not None
        if self.positions is not None:
            self.keys.index_copy_(2, self.positions, key_states)
            self.values.index_copy_(2, self.positions, value_states)
            return self.keys, self.values
        start, end = self.used, self.used + key_states.shape[-2]
        self.keys[:, :, start:end] = key_states
        self.values[:, :, start:end] = value_states
        self.used = end
        return self.keys[:, :, :end], self.values[:, :, :end]

    def get_seq_length(self) -> int:
        return self.used


@dataclass(frozen=True)
class StepGraph:
    """A recorded forward pass for a fixed number of tokens, with its input and output."""

    graph: torch.cuda.CUDAGraph
    ids: Tensor
    start: Tensor
    logits: Tensor


class HFModel:
    """A causal model with a single-sequence cache that supports O(1) rollback.

    A forward pass launches hundreds of small GPU operations. For one token the GPU finishes
    them faster than Python can launch them, so a small model is hardly faster than a big one.
    ``graph_tokens=n`` records the passes for 1 to n tokens as CUDA graphs, which replay with a
    single launch. Longer inputs, such as prompts, still run normally.
    """

    def __init__(
        self, model: PreTrainedModel, max_length: int = 2048, graph_tokens: int = 0
    ) -> None:
        config = model.config
        if any(kind != "full_attention" for kind in getattr(config, "layer_types", None) or []):
            raise ValueError("only models with full attention in every layer are supported")
        limit = config.max_position_embeddings
        if not 1 <= max_length <= limit:
            raise ValueError(f"max_length must be between 1 and {limit}")
        self._model = model.eval()
        self.max_length = max_length
        self._layers = [PreallocatedLayer(max_length) for _ in range(config.num_hidden_layers)]
        self._cache = Cache(layers=[*self._layers])
        self._length = 0
        self._graphs: dict[int, StepGraph] = {}
        if graph_tokens:
            self._record_graphs(min(graph_tokens, max_length))

    @classmethod
    def load(
        cls,
        name: str,
        *,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
        max_length: int = 2048,
        graph_tokens: int = 0,
    ) -> HFModel:
        # By default transformers swaps in compiled kernels that it downloads from the Hub.
        # Stock PyTorch code keeps results reproducible and runs nothing remote.
        model = AutoModelForCausalLM.from_pretrained(
            name, dtype=dtype, device_map=device, use_kernels=False
        )
        return cls(model, max_length, graph_tokens)

    @property
    def device(self) -> torch.device:
        return torch.device(self._model.device)

    @property
    def vocab_size(self) -> int:
        return int(self._model.config.vocab_size)

    @property
    def eos_ids(self) -> frozenset[int]:
        """Tokens that end a reply. Chat models often have more than one."""
        config = self._model.generation_config
        ids = config.eos_token_id if config is not None else None
        if ids is None:
            return frozenset()
        return frozenset([ids] if isinstance(ids, int) else ids)

    @property
    def length(self) -> int:
        return self._length

    @torch.inference_mode()
    def forward(self, ids: Tensor, keep: int) -> Tensor:
        end = self._length + len(ids)
        if end > self.max_length:
            raise ValueError(f"sequence of {end} tokens exceeds max_length={self.max_length}")
        step = self._graphs.get(len(ids))
        if step is not None:
            step.ids.copy_(ids)
            step.start.fill_(self._length)
            step.graph.replay()
            self._length = end
            return step.logits[-keep:].clone()  # The next replay overwrites the original.
        output = self._model(ids[None], cache=self._cache, use_cache=True, logits_to_keep=keep)
        self._length = end
        logits: Tensor = output.logits[0]
        return logits

    def rollback(self, length: int) -> None:
        if not 0 <= length <= self._length:
            raise ValueError(f"cannot roll back from {self._length} to {length} tokens")
        self._length = length
        for layer in self._layers:
            layer.used = length

    @torch.inference_mode()
    def _record_graphs(self, longest: int) -> None:
        if self.device.type != "cuda":
            raise ValueError("CUDA graphs need a CUDA device")
        self.forward(torch.zeros(1, dtype=torch.long, device=self.device), keep=1)
        pool = torch.cuda.graph_pool_handle()
        # Longest first, so that the shorter ones fit in the memory it leaves in the pool.
        for n in range(longest, 0, -1):
            ids = torch.zeros(n, dtype=torch.long, device=self.device)
            start = torch.zeros((), dtype=torch.long, device=self.device)
            for _ in range(2):  # Lazy setup must not happen during recording.
                self._fixed_shape_forward(ids, start)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                logits = self._fixed_shape_forward(ids, start)
            self._graphs[n] = StepGraph(graph, ids, start, logits)
        self.rollback(0)

    def _fixed_shape_forward(self, ids: Tensor, start: Tensor) -> Tensor:
        """Same result as ``forward``, but no shape or Python value depends on ``start``."""
        positions = start + torch.arange(len(ids), device=self.device)
        slots = torch.arange(self.max_length, device=self.device)
        mask = slots[None, :] <= positions[:, None]
        for layer in self._layers:
            layer.positions = positions
        try:
            output = self._model(
                ids[None],
                cache=self._cache,
                use_cache=True,
                position_ids=positions[None],
                attention_mask=mask[None, None],
            )
        finally:
            for layer in self._layers:
                layer.positions = None
        logits: Tensor = output.logits[0]
        return logits


def step_ms(model: HFModel, tokens: int, repeats: int = 30, context: int = 256) -> float:
    """Median time to push ``tokens`` tokens through a model with ``context`` cached tokens."""
    ids = torch.randint(0, min(1000, model.vocab_size), (context + tokens,), device=model.device)
    model.rollback(0)
    model.forward(ids[:context], keep=1)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.forward(ids[context:], keep=tokens).argmax(-1).tolist()  # Waits for the GPU.
        times.append(time.perf_counter() - start)
        model.rollback(context)
    model.rollback(0)
    return median(times[repeats // 6 :]) * 1000
