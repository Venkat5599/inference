# specdec

[![CI](https://github.com/Venkat5599/remote-inference-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Venkat5599/remote-inference-engine/actions/workflows/ci.yml)

A speculative decoding engine for PyTorch, with tests that prove its output is the target model's
output, and benchmarks that also show where speculation loses. It comes with an OpenAI-compatible server and a
page that shows every pass of the model.

![The demo page: 71 tokens in 71 passes and 1.28 s, next to the same 71 tokens in 17 passes and 0.44 s](docs/demo.png)

A language model writes one token per forward pass, and each pass reads all of its weights from
memory. Speculative decoding guesses the next few tokens cheaply and checks all the guesses in a
single pass. The output does not change; only the number of passes does.

Three sources of guesses:

- **model**: a smaller model from the same family (Qwen2.5 0.5B drafting for 1.5B)
- **ngram**: copies what followed the last occurrence of the current words, with no draft model
- **hybrid**: decides every round which of the two should pay more, from their recent acceptance

## Results

<!-- results:graphs -->

- NVIDIA GeForce RTX 4060 Laptop GPU, float16, PyTorch 2.14.1+cu126, transformers 5.27.1, Windows
- Target Qwen/Qwen2.5-1.5B-Instruct (3002 MiB), draft Qwen/Qwen2.5-0.5B-Instruct (967 MiB), peak with both loaded 3985 MiB
- Greedy, up to 128 new tokens, 2 prompts per workload, median of 3 interleaved passes
- Target step: 15.7 ms for 1 token, 17.6 ms for 3 tokens, 17.7 ms for 5 tokens, 17.7 ms for 9 tokens. Draft step: 7.1 ms. Cost ratio: 0.45
- Baseline time to first token: 36 to 38 ms
- Output differed from the baseline in 1 of 54 prompt and configuration pairs

Speedup over the baseline (share of drafted tokens accepted):

| config | code | summary | chat |
| --- | ---: | ---: | ---: |
| baseline | 62.5 tok/s | 62.3 tok/s | 62.0 tok/s |
| model-k2 | 1.48x (100%) | 1.32x (81%) | 1.19x (67%) |
| model-k4 | 1.69x (98%) | 1.33x (70%) | 1.16x (56%) |
| model-k8 | 1.88x (97%) | 1.37x (64%) | 0.94x (37%) |
| model-auto | 1.87x (100%) | 1.31x (75%) | 1.21x (71%) |
| ngram-k2 | 2.30x (81%) | 1.56x (44%) | 1.09x (14%) |
| ngram-k4 | 3.43x (76%) | 1.71x (29%) | 1.10x (8%) |
| ngram-k8 | 4.57x (63%) | 1.91x (19%) | 1.12x (5%) |
| ngram-auto | 4.60x (66%) | 1.77x (23%) | 1.07x (13%) |
| hybrid-auto | 4.29x (65%) | 1.75x (33%) | 1.25x (28%) |

Predicted / measured speedup of the model drafter:

| config | code | summary | chat |
| --- | ---: | ---: | ---: |
| model-k2 | 1.57x / 1.48x | 1.37x / 1.32x | 1.22x / 1.19x |
| model-k4 | 1.76x / 1.69x | 1.37x / 1.33x | 1.13x / 1.16x |
| model-k8 | 1.91x / 1.88x | 1.20x / 1.37x | 0.85x / 0.94x |

<!-- /results -->

What the numbers say:

- **The workload decides.** Code edits repeat their input, so copying wins by a wide margin. Open
  chat repeats almost nothing, and gains are small.
- **More drafting is not always better.** Each extra model draft token costs almost half a target
  step. On chat, 8 of them cost more than they save.
- **The cost model works.** With acceptance rate and step times as its only inputs, it predicts the
  measured speedup of the model drafter to within about 15%, enough to choose the draft length. The `auto`
  configurations do that while running.
- **There is no single best drafter.** The hybrid is the best configuration on chat, where copying
  has little to offer. On code and summaries it falls 5 to 10% behind plain copying with `k` = 8,
  because it sometimes asks the draft model when copying would have done better. Copying also saves
  the memory of a second model.
- **Drafting with a model delays the first token**, because the draft model has to read the prompt
  too. The hybrid avoids this when its first draft can be copied.

### Conversations

Chat clients send the whole conversation again on every turn. The server keeps what is still valid in
the cache and reads only the rest. Same model and machine, median of 3 passes:

<!-- results:conversation -->

| turn | prompt tokens | already cached | first token | with reuse |
| --- | ---: | ---: | ---: | ---: |
| 1 | 224 | 0 | 37 ms | 38 ms |
| 2 | 321 | 303 | 48 ms | 43 ms |
| 3 | 421 | 400 | 58 ms | 40 ms |
| 4 | 683 | 495 | 88 ms | 42 ms |
| 5 | 782 | 762 | 103 ms | 44 ms |
| 6 | 873 | 857 | 111 ms | 38 ms |

<!-- /results -->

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
| [`drafters.py`](src/specdec/drafters.py) | The three drafters: draft model, copying, and the hybrid of both |
| [`policy.py`](src/specdec/policy.py) | Draft length, fixed or chosen from the cost model. It can switch drafting off |
| [`engine.py`](src/specdec/engine.py) | The loop, streaming and per-request statistics |
| [`text.py`](src/specdec/text.py) | Tokens to text while streaming, and stop strings |
| [`serving/`](src/specdec/serving) | The server: queue and worker thread, HTTP API, metrics, demo page |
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
- **Prefix reuse:** the next turn, a repeated request, an edited turn and a request after a failed
  round must all give the same output as empty caches.
- **The server:** a full queue, cancelled and expired requests, crashes and shutdown are tested with
  a model that the test can pause.
- **The container:** CI builds the CPU image, checks over HTTP that a small real model gives the same
  reply with and without speculation, and stops it with SIGTERM.

The real-model test uses a float32 target. In half precision, reading one token and reading several
round differently, so two nearly tied tokens can swap places. This affects any engine that
batches differently. The results above state how often it happened.

## Server

```sh
uv sync --extra serve
uv run specdec-serve          # then open http://127.0.0.1:8000
```

Any OpenAI client works with `base_url="http://127.0.0.1:8000/v1"`:

```sh
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Name three primes."}], "stream": true}'
```

| | |
| --- | --- |
| Choosing a drafter | `"speculation"`: `hybrid` (default), `copy`, `model` or `none`, per request |
| Seeing each round | `"trace": true` adds timing, and which text was drafted, to a stream |
| Load | One request runs, 16 wait (`--max-queue`), further ones get 429 with `Retry-After` |
| Giving up | A client that hangs up frees the GPU after the current round. `--timeout` covers waiting too |
| Operations | `/healthz` fails when a restart is needed, `/readyz` during shutdown, `/metrics` is for Prometheus |
| Access | Listens on localhost. Other addresses need a key in `SPECDEC_API_KEY`, sent as a bearer token |
| Unsupported fields | Refused with a 400, such as `tools` or `n` above 1, rather than ignored |

Logs have one JSON line per request with counts and timings, and never the text. `/metrics` and the
health checks need no key, so keep them on a private network. TLS belongs in a proxy in front.

### Docker

```sh
docker build -t specdec .
docker run --gpus all -p 127.0.0.1:8000:8000 -v specdec-models:/models \
  -e SPECDEC_API_KEY=choose-a-key specdec
```

The key is required, because a container listens on all of its addresses. The demo page is off when a
key is set; use `specdec-serve` directly to see it. The models are downloaded on the first start and
kept in the volume. The GPU image needs the NVIDIA Container Toolkit and has not been tested; CI tests
the CPU one, built with `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu`.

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
uv sync --extra serve          # the tests cover the server too
uv run pytest                  # no GPU or downloads needed
uv run pytest -m gpu           # real models
uv run python benchmarks/run.py --out benchmarks/results/graphs.json
uv run python benchmarks/conversation.py --out benchmarks/results/conversation.json
uv run python benchmarks/report.py   # rewrites the tables above from the results files
```

## Limits

- One request at a time; the others wait. Batching requests is a different way to use the same spare
  compute, so the gains here would shrink under heavy load. To serve many users from one GPU, use an
  engine with continuous batching, such as vLLM.
- The cache holds one conversation, so prefix reuse helps when turns of the same one follow each
  other.
- Six prompts on one laptop GPU show the pattern, not a general figure.
- Both models need the same vocabulary, and full attention in every layer.

## License

MIT
