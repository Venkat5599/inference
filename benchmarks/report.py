"""Write the benchmark tables in README.md from the results files.

python benchmarks/report.py           # update README.md
python benchmarks/report.py --check   # fail if README.md does not match the results
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
RESULTS = ROOT / "benchmarks" / "results"
BLOCK = re.compile(r"(<!-- results:([\w.-]+) -->\n).*?(<!-- /results -->)", re.DOTALL)


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def render(result: dict[str, Any]) -> str:
    meta, steps, summary = result["meta"], result["steps"], result["summary"]
    cells = {(r["workload"], r["config"]): r for r in summary}
    workloads = list(dict.fromkeys(r["workload"] for r in summary))
    configs = list(dict.fromkeys(r["config"] for r in summary))

    speed_rows = []
    for config in configs:
        line = [config]
        for workload in workloads:
            row = cells[workload, config]
            if config == "baseline":
                line.append(f"{row['tokens_per_s']:.1f} tok/s")
            else:
                line.append(f"{row['speedup']:.2f}x ({row['acceptance'] or 0:.0%})")
        speed_rows.append(line)

    predicted_rows = []
    for config in configs:
        if "predicted_speedup" not in cells[workloads[0], config]:
            continue
        predicted_rows.append(
            [config]
            + [
                f"{cells[w, config]['predicted_speedup']:.2f}x / {cells[w, config]['speedup']:.2f}x"
                for w in workloads
            ]
        )

    target = {int(n): ms for n, ms in steps["target_ms"].items()}
    draft_ms = steps["draft_ms"]["1"]
    ttft = [cells[w, "baseline"]["ttft_ms"] for w in workloads]
    diverged = sum(r["diverged"] for r in summary if r["config"] != "baseline")
    total = sum(r["prompts"] for r in summary if r["config"] != "baseline")
    model_peak = max(r["peak_mib"] for r in summary)
    facts = [
        f"{meta['gpu']}, {meta['dtype']}, PyTorch {meta['torch']}, "
        f"transformers {meta['transformers']}, {meta['os']}",
        f"Target {meta['target']} ({meta['target_mib']:.0f} MiB), "
        f"draft {meta['draft']} ({meta['draft_mib']:.0f} MiB), "
        f"peak with both loaded {model_peak:.0f} MiB",
        f"Greedy, up to {meta['max_new_tokens']} new tokens, "
        f"{cells[workloads[0], 'baseline']['prompts']} prompts per workload, "
        f"median of {meta['passes']} interleaved passes",
        "Target step: "
        + ", ".join(f"{ms:.1f} ms for {n} token{'s' * (n > 1)}" for n, ms in target.items())
        + f". Draft step: {draft_ms:.1f} ms. Cost ratio: {draft_ms / target[1]:.2f}",
        f"Baseline time to first token: {min(ttft):.0f} to {max(ttft):.0f} ms",
        f"Output differed from the baseline in {diverged} of {total} "
        "prompt and configuration pairs",
    ]
    parts = [
        "\n".join(f"- {fact}" for fact in facts),
        "Speedup over the baseline (share of drafted tokens accepted):",
        table(["config", *workloads], speed_rows),
        "Predicted / measured speedup of the model drafter:",
        table(["config", *workloads], predicted_rows),
    ]
    return "\n\n".join(parts) + "\n"


def render_conversation(result: dict[str, Any]) -> str:
    rows = [
        [
            str(t["turn"]),
            f"{t['prompt_tokens']:.0f}",
            f"{t['cached_tokens']:.0f}",
            f"{t['ttft_ms']:.0f} ms",
            f"{t['ttft_ms_reuse']:.0f} ms",
        ]
        for t in result["turns"]
    ]
    header = ["turn", "prompt tokens", "already cached", "first token", "with reuse"]
    return table(header, rows) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    def fill(match: re.Match[str]) -> str:
        result = json.loads((RESULTS / f"{match[2]}.json").read_text(encoding="utf-8"))
        body = render_conversation(result) if "turns" in result else render(result)
        return f"{match[1]}\n{body}\n{match[3]}"

    old = README.read_text(encoding="utf-8")
    new, count = BLOCK.subn(fill, old)
    if count == 0:
        print("README.md has no results block", file=sys.stderr)
        return 1
    if args.check:
        if new != old:
            print("README.md is out of date: run python benchmarks/report.py", file=sys.stderr)
        return int(new != old)
    README.write_text(new, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
