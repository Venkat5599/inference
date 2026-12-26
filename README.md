# specdec

A speculative decoding engine for PyTorch, with tests that prove its output is the target model's
output, and benchmarks that also show where speculation loses.

A language model writes one token per forward pass, and each pass reads all of its weights from
memory. Speculative decoding guesses the next few tokens cheaply and checks all the guesses in a
single pass. The output does not change; only the number of passes does.

Two sources of guesses:

- **model**: a smaller model from the same family (Qwen2.5 0.5B drafting for 1.5B)
- **ngram**: copies what followed the last occurrence of the current words, with no draft model

## Results

<!-- results:graphs -->

- NVIDIA GeForce RTX 4060 Laptop GPU, float16, PyTorch 2.14.1+cu126, transformers 5.27.1, Windows
- Target Qwen/Qwen2.5-1.5B-Instruct (3002 MiB), draft Qwen/Qwen2.5-0.5B-Instruct (967 MiB), peak with both loaded 3985 MiB
- Greedy, up to 128 new tokens, 2 prompts per workload, median of 3 interleaved passes
- Target step: 15.8 ms for 1 token, 17.7 ms for 3 tokens, 17.7 ms for 5 tokens, 17.6 ms for 9 tokens. Draft step: 7.1 ms. Cost ratio: 0.45
- Baseline time to first token: 37 to 38 ms
- Output differed from the baseline in 1 of 48 prompt and configuration pairs

Speedup over the baseline (share of drafted tokens accepted):

| config | code | summary | chat |
| --- | ---: | ---: | ---: |
| baseline | 62.3 tok/s | 61.7 tok/s | 61.5 tok/s |
| model-k2 | 1.47x (100%) | 1.32x (81%) | 1.19x (67%) |
| model-k4 | 1.69x (98%) | 1.34x (70%) | 1.16x (56%) |
| model-k8 | 1.88x (97%) | 1.38x (64%) | 0.94x (37%) |
| model-auto | 1.87x (100%) | 1.34x (77%) | 1.20x (70%) |
| ngram-k2 | 2.30x (81%) | 1.55x (44%) | 1.08x (14%) |
| ngram-k4 | 3.43x (76%) | 1.71x (29%) | 1.09x (8%) |
| ngram-k8 | 4.56x (63%) | 1.90x (19%) | 1.11x (5%) |
| ngram-auto | 4.54x (66%) | 1.76x (23%) | 1.06x (13%) |

Predicted / measured speedup of the model drafter:

| config | code | summary | chat |
| --- | ---: | ---: | ---: |
| model-k2 | 1.58x / 1.47x | 1.38x / 1.32x | 1.23x / 1.19x |
| model-k4 | 1.77x / 1.69x | 1.38x / 1.34x | 1.14x / 1.16x |
| model-k8 | 1.93x / 1.88x | 1.21x / 1.38x | 0.86x / 0.94x |

<!-- /results -->

What the numbers say:

- **The workload decides.** Code edits repeat their input, so copying wins by a wide margin. Open
  chat repeats almost nothing, and gains are small.
- **More drafting is not always better.** Each extra model draft token costs almost half a target
  step. On chat, 8 of them cost more than they save.
- **The cost model works.** With acceptance rate and step times as its only inputs, it predicts the
  measured speedup of the model drafter to within about 15%, enough to choose the draft length. The `auto`
  configurations do that while running.
- **Drafting with a model delays the first token**, because the draft model has to read the prompt
  too.

## Two problems that hid the speedup

**A small draft model was not cheaper.** A forward pass launches hundreds of small GPU operations,
and for one token the GPU finishes them faster than Python launches them. The 0.5B model therefore
took almost as long as the 1.5B model, and drafting with it barely broke even on code and was slower
elsewhere. Recording each step as a CUDA graph replays it with one launch. This also makes plain
decoding about twice as fast, and the table above compares against that faster baseline. Without graphs, the same benchmark gives:

<details>
<summary>Results without CUDA graphs</summary>

<!-- results:eager -->

- NVIDIA GeForce RTX 4060 Laptop GPU, float16, PyTorch 2.14.1+cu126, transformers 5.27.1, Windows
- Target Qwen/Qwen2.5-1.5B-Instruct (2944 MiB), draft Qwen/Qwen2.5-0.5B-Instruct (942 MiB), peak with both loaded 3950 MiB
- Greedy, up to 128 new tokens, 2 prompts per workload, median of 2 interleaved passes
- Target step: 33.0 ms for 1 token, 41.3 ms for 3 tokens, 37.4 ms for 5 tokens, 42.3 ms for 9 tokens. Draft step: 28.8 ms. Cost ratio: 0.87
- Baseline time to first token: 34 to 37 ms
- Output differed from the baseline in 2 of 48 prompt and configuration pairs

Speedup over the baseline (share of drafted tokens accepted):

| config | code | summary | chat |
| --- | ---: | ---: | ---: |
| baseline | 29.9 tok/s | 31.3 tok/s | 31.2 tok/s |
| model-k2 | 0.97x (100%) | 0.85x (81%) | 0.79x (67%) |
| model-k4 | 1.06x (98%) | 0.79x (70%) | 0.69x (56%) |
| model-k8 | 1.05x (97%) | 0.75x (64%) | 0.53x (37%) |
| model-auto | 0.99x (100%) | 0.90x (80%) | 0.96x (80%) |
| ngram-k2 | 2.24x (81%) | 1.45x (44%) | 1.03x (14%) |
| ngram-k4 | 3.36x (76%) | 1.63x (29%) | 1.03x (8%) |
| ngram-k8 | 4.65x (63%) | 1.77x (19%) | 1.02x (5%) |
| ngram-auto | 4.43x (66%) | 1.65x (23%) | 1.02x (13%) |

Predicted / measured speedup of the model drafter:

| config | code | summary | chat |
| --- | ---: | ---: | ---: |
| model-k2 | 1.09x / 0.97x | 0.95x / 0.85x | 0.85x / 0.79x |
| model-k4 | 1.10x / 1.06x | 0.86x / 0.79x | 0.71x / 0.69x |
| model-k8 | 1.11x / 1.05x | 0.70x / 0.75x | 0.49x / 0.53x |

<!-- /results -->

</details>

**Windows ran the process in efficiency mode.** Started from a background terminal, Python was put
on slow cores at a low clock, and launching one GPU operation took about 90 us instead of 12 us.
`specdec.power` opts out of this. If GPU code is oddly slow on a Windows laptop, check this first.

## How it works

Each round:

1. The drafter proposes up to `k` tokens.
2. The target reads all of them in one pass and scores every position.
3. The longest acceptable prefix is kept, plus one token from the target itself, so a round always
   makes progress.
4. Both KV caches are cut back to the accepted length.

| File | Job |
| --- | --- |
| [`sampling.py`](src/specdec/sampling.py) | Accept or reject. Greedy compares tokens; sampling follows Algorithm 1 of [Leviathan et al.](https://arxiv.org/abs/2211.17192) |
| [`drafters.py`](src/specdec/drafters.py) | The two drafters |
| [`policy.py`](src/specdec/policy.py) | Draft length, fixed or chosen from the cost model. It can switch drafting off |
| [`engine.py`](src/specdec/engine.py) | The loop, streaming and per-request statistics |
| [`hf.py`](src/specdec/hf.py) | Hugging Face models with a preallocated KV cache and CUDA graphs. A rollback sets one integer |

## How correctness is tested

- **Greedy:** output must equal plain decoding for every drafter and draft length. The toy model's
  logits depend on every cached token, so a wrong cache changes the output.
- **Sampling:** thousands of generations are compared with the exact distribution of the target,
  using a chi-square test, with and without top-k and top-p.
- **The tests themselves:** a deliberately corrupted rollback and a deliberately wrong
  acceptance rule must both be caught.
- **Real models:** the Qwen pair must match `transformers`' own `generate` token for token, with and
  without CUDA graphs.

The real-model test uses a float32 target. In half precision, reading one token and reading several
round differently, so two nearly tied tokens can swap places. This affects any engine that
batches differently. The results above state how often it happened.

## Usage

Needs Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). An NVIDIA GPU is needed for useful
speed.

```sh
uv sync
uv run specdec "Explain what a KV cache is."                     # n-gram drafter
uv run specdec --drafter model -k auto "Explain what a KV cache is."
```

```python
from specdec.drafters import ModelDrafter
from specdec.engine import SpeculativeEngine
from specdec.hf import HFModel
from specdec.policy import FixedK

target = HFModel.load("Qwen/Qwen2.5-1.5B-Instruct", graph_tokens=5)
draft = HFModel.load("Qwen/Qwen2.5-0.5B-Instruct", graph_tokens=2)
engine = SpeculativeEngine(target, ModelDrafter(draft), FixedK(4))
completion = engine.generate(prompt_token_ids, max_new_tokens=200)
```

Checks and benchmarks:

```sh
uv run pytest                  # no GPU or downloads needed
uv run pytest -m gpu           # real models
uv run python benchmarks/run.py --out benchmarks/results/graphs.json
uv run python benchmarks/report.py   # rewrites the tables above from the results files
```

## Limits

- One request at a time. Batching requests is a different way to use the same spare compute, so
  the gains here would shrink under heavy load.
- Six prompts on one laptop GPU show the pattern, not a general figure.
- Both models need the same vocabulary, and full attention in every layer.

## License

MIT
