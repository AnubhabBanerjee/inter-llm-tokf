**License notice**
This project is **source-available** under the **[PolyForm Noncommercial License 1.0.0](LICENSE)** — free for personal, research, teaching, and internal-evaluation use.

**Any commercial use, redistribution as part of a commercial product, or paid hosted deployment requires a separate commercial license.** See [`COMMERCIAL.md`](COMMERCIAL.md) or contact `https://github.com/AnubhabBanerjee`.

Unauthorized commercial use or redistribution is a violation of the license terms.

---

<img width="1536" height="1024" alt="OKF pipeline architecture: three agents of decreasing size hand off pre-tokenized arrays through shared memory instead of re-tokenizing text" src="docs/assets/architecture_banner.png" />

---

# OKF (Our Interpretation): Share Tokenized Knowledge Between LLM Agents Without Re-Tokenizing

A worked example of an agent-to-agent hand-off built on top of Google Cloud's **[Open Knowledge Format (OKF)](https://cloud.google.com/blog/products/data-analytics/how-the-open-knowledge-format-can-improve-data-sharing)** skeleton -- a Markdown + YAML frontmatter convention -- extended here with one extra load-bearing field (`token_pointer`) so the hand-off can carry a pre-computed token-ID array instead of forcing the receiver to re-tokenize the same text. See "The OKF file format" below for exactly how this repo's required frontmatter fields diverge from Google's spec, and why. This repo implements the end-to-end idea as a 3-stage pipeline -- Qwen2.5-Coder-7B, 3B, and 1.5B-Instruct, each running as its own process on a single GPU -- and every number quoted below comes from an actual run of this code, not a projection.

If "two agents" and "three agents" both appear in this README, that is intentional: the *pattern* this repo demonstrates is a two-agent hand-off (Agent N tokenizes, Agent N+1 injects), and the pipeline simply repeats that pattern twice in a row (1 -> 2, then 2 -> 3) to show it composes.

---

## The problem this solves

You have a chain of LLM agents that all need to look at the same piece of text. Maybe Agent 1 drafts something, Agent 2 reviews it, Agent 3 summarizes the review. The obvious implementation is: each agent gets the text as a string, and each agent's own tokenizer turns that string into token IDs before it can run a forward pass.

That's redundant work. If Agent 1 already tokenized the text once, and Agent 2 uses a tokenizer with the *exact same vocabulary*, Agent 2 doesn't need to re-run the BPE merge algorithm over the same characters again -- it can take Agent 1's integer array and feed it straight into its own embedding layer.

The catch, and the reason this is more than a one-line optimization: **this
is only safe if every agent in the chain shares one identical tokenizer**.
Qwen2.5-Coder-7B/3B/1.5B-Instruct differ in `hidden_size` (3584 / 2048 /
1536), which is exactly why their KV caches can never be shared -- but they
are documented to share one BPE vocabulary across the whole Qwen2.5 family.
This repo does not take that on faith; [`utils/env_checks.py`](utils/env_checks.py)
loads all three tokenizers and asserts byte-for-byte vocabulary equality
before any model is trusted to consume another model's token IDs.

## Architecture

```mermaid
flowchart LR
    raw["data/raw_input.txt"] --> a1["Agent 1: Architect (7B tokenizer only)"]
    a1 -->|"writes .npy + OKF .md"| shm[("/dev/shm/qwen_tokens/")]
    a1 -->|"OKF .md, stage=1"| okf[("okf_workspace/")]
    okf --> a2["Agent 2: Protocol Engineer (3B)"]
    shm --> a2
    a2 -->|"generate() on injected tokens"| a2out["evaluation text"]
    a2out -->|"tokenize once, write .npy + OKF .md"| shm
    a2out -->|"OKF .md, stage=2"| okf
    okf --> a3["Agent 3: Edge Analyst (1.5B)"]
    shm --> a3
    a3 -->|"generate() on injected tokens"| final["final report, OKF .md stage=3"]
    final --> okf
```

Each agent is a **separate OS process** (`src/run_pipeline.py` launches them
via `subprocess.run`, one at a time). That's deliberate: a CUDA context only
releases its VRAM when the process holding it exits, so this is what lets a
7B, then a 3B, then a 1.5B model each get the GPU to themselves in turn,
without ever needing all three resident in memory simultaneously.

## The OKF file format

**OKF** here refers to Google Cloud's
[Open Knowledge Format](https://cloud.google.com/blog/products/data-analytics/how-the-open-knowledge-format-can-improve-data-sharing)
(spec: [`GoogleCloudPlatform/knowledge-catalog/okf`](https://github.com/GoogleCloudPlatform/knowledge-catalog/tree/main/okf),
v0.1 published 12 June 2026, v0.2 current). Google's OKF is a vendor-neutral
spec for representing knowledge as a directory of UTF-8 Markdown files with
YAML frontmatter, where each file is one *concept*; the only required
frontmatter field is `type`, and everything else is optional metadata.

**This repo is not a strict Google-OKF v0.2 producer.** It reuses the OKF
*skeleton* -- one Markdown file per unit of work, YAML frontmatter plus a
human-readable Markdown body -- for a job the general spec was not written
for: an agent-to-agent hand-off of pre-tokenized integer arrays. So this
repo's required frontmatter fields diverge from Google's: instead of a
required `type`, it requires `block_id`, `source_agent`, `stage`, `title`,
`tags`, `token_pointer`, `token_count`, `tokenizer_model_id`, and
`created_at` (see [`utils/okf_parser.py`](utils/okf_parser.py)'s
`REQUIRED_FRONTMATTER_KEYS`). The load-bearing addition is `token_pointer`
-- an absolute path into `/dev/shm/qwen_tokens/` -- which the general OKF
spec does not define, because it was designed for durable knowledge sharing
between humans and agents, not for a shared-memory hand-off between
short-lived agent processes on the same GPU host.

In short: this is *this repo's own interpretation of OKF*. Conforming in
spirit (same Markdown+YAML aesthetic, same "standardise the interoperability
surface, not the content model" instinct), not in strict conformance. If you
need strict Google-OKF v0.2 bundles, add a `type: Agent Hand-off Block`
field and demote the current required fields to optional metadata.

A real example this pipeline produces:

```markdown
---
block_id: block_004_routing_and_signaling_integration_points
source_agent: agent_1_architect
stage: 1
title: Routing and Signaling Integration Points
tags:
- routing
- signaling
- security
- deployment
token_pointer: /dev/shm/qwen_tokens/block_004_routing_and_signaling_integration_points.npy
token_count: 3437
tokenizer_model_id: Qwen/Qwen2.5-Coder-7B-Instruct
created_at: '2026-08-04T12:43:07.565457+00:00'
---

The Protocol Engineer agent's primary responsibility is evaluating
routing and signaling integration points between the orchestration
layer and the existing SBI-based signaling fabric...
```

`token_pointer` is the load-bearing field: it is an absolute path into
`/dev/shm`, a RAM-backed tmpfs mount, so reading it back is a memcpy, never a
disk seek. Every other field exists to support routing/provenance decisions
*around* that one array -- which agent produced it, which model's tokenizer
it is valid for, and (`tags`) which downstream agent should even look at it.

## Repository layout

```
okf/
├── data/raw_input.txt          # synthetic design doc this pipeline processes
├── okf_workspace/               # generated OKF .md files from a real run
├── src/
│   ├── agent_1_architect.py     # 7B tokenizer only -- splits + tags + tokenizes
│   ├── agent_2_protocol_eval.py # 3B -- direct token ingestion, generates an evaluation
│   ├── agent_3_latency_report.py# 1.5B -- direct token ingestion, generates the final report
│   └── run_pipeline.py          # orchestrator: prechecks -> 3 agents -> shm cleanup
├── utils/
│   ├── token_manager.py         # save/load int64 .npy arrays in /dev/shm, capacity + cleanup
│   ├── okf_parser.py            # OKF YAML frontmatter schema, read/write
│   ├── model_loader.py          # transformers wrapper: text path vs. token-injection path
│   ├── env_checks.py            # tokenizer-equivalence + shm/GPU preconditions
│   └── pipeline_config.py       # shared constants (e.g. which tags route to Agent 2)
├── scripts/benchmark.py         # Metric 1 (TTFT) + Metric 2 (semantic fidelity) verification
├── docs/assets/                 # README image
└── requirements.txt
```

## Running it

Requirements: an NVIDIA GPU with CUDA (this was built and measured against a
single H100 80GB, but any CUDA GPU with enough free memory to hold a 7B
bf16 checkpoint plus headroom will work), and the packages in
`requirements.txt`.

```bash
pip install -r requirements.txt

# Run the full 3-agent pipeline (downloads the 3 Qwen2.5-Coder checkpoints
# on first run, then reuses the local Hugging Face cache):
python src/run_pipeline.py

# Verify Metric 1 (TTFT reduction) and Metric 2 (semantic fidelity):
python scripts/benchmark.py

# Or run/debug any single stage directly:
python src/agent_1_architect.py
python src/agent_2_protocol_eval.py
python src/agent_3_latency_report.py
```

`run_pipeline.py` runs the pre-execution checks first (tokenizer
equivalence across all 3 models, `/dev/shm` capacity, GPU memory), clears
stale `okf_workspace/` output from any previous run, runs the 3 agents in
strict sequence, and clears `/dev/shm/qwen_tokens/` again on the way out --
whether or not a stage failed.

## What actually happened when this ran

Against `data/raw_input.txt` (a synthetic mobile-core-network design doc --
roughly 8,200 tokens across 7 sections, 3 of which get tagged `routing`/
`signaling` and routed to Agent 2):

```
[run_pipeline] starting Agent 1 (Architect) (agent_1_architect.py) ...
[agent_1_architect] split raw_input.txt into 7 blocks
[run_pipeline] Agent 1 (Architect) finished in 3.9s
[run_pipeline] starting Agent 2 (Protocol Engineer) (agent_2_protocol_eval.py) ...
[agent_2_protocol_eval] found 3 block(s) tagged routing/signaling
[agent_2_protocol_eval] evaluated block_002_mobile_core_network_overview (ttft=364.9 ms, total=4.00 s)
[agent_2_protocol_eval] evaluated block_003_agent_orchestration_layer_mcp_and_a2a_protocols (ttft=46.9 ms, total=3.55 s)
[agent_2_protocol_eval] evaluated block_004_routing_and_signaling_integration_points (ttft=66.7 ms, total=3.56 s)
[run_pipeline] Agent 2 (Protocol Engineer) finished in 18.7s
[run_pipeline] starting Agent 3 (Edge Analyst) (agent_3_latency_report.py) ...
[agent_3_latency_report] found 3 evaluation(s) from the Protocol Engineer agent
[run_pipeline] Agent 3 (Edge Analyst) finished in 15.7s
[run_pipeline] cleaning up /dev/shm/qwen_tokens/ ...
[run_pipeline] pipeline complete in 41.3s -- 3 final report(s) in okf_workspace
```

(Agent 2's first sample includes the 3B checkpoint's cuBLAS/kernel warm-up
cost baked into that one TTFT number -- `scripts/benchmark.py` runs a
dedicated throwaway warm-up call before its own timed measurements to avoid
exactly that skew.)

And the benchmark, comparing the real token-injection path against a naive
string-prompt baseline on the same 3 blocks (median of 7 repeated trials per
block, to smooth out millisecond-scale scheduling/GPU-clock jitter):

```
=== Benchmarking Qwen/Qwen2.5-Coder-3B-Instruct ===
  Metric 1 (TTFT reduction): mean_baseline=69.3 ms, mean_injection=49.9 ms, reduction=28.0% -- PASS
  Metric 2 (semantic fidelity): PASS

=== Benchmarking Qwen/Qwen2.5-Coder-1.5B-Instruct ===
  Metric 1 (TTFT reduction): mean_baseline=49.6 ms, mean_injection=30.9 ms, reduction=37.8% -- PASS
  Metric 2 (semantic fidelity): PASS

[benchmark] ALL ACCEPTANCE METRICS PASSED
```

**Why the reduction differs by model size:** the tokenizer's CPU cost is the
same string, tokenized once, regardless of which model reads the result --
but GPU forward-pass latency scales with model size. For the smaller 1.5B
model, that GPU-side floor is lower, so the (roughly fixed) tokenizer cost
it avoids is a *larger* fraction of its total time-to-first-token. This is
also why blindly growing the input document further does not push the
reduction toward 100%: past a certain size, GPU compute time itself starts
growing too, and the percentage plateaus rather than climbing indefinitely.

## Design decisions worth knowing about

- **Agent 1 loads only a tokenizer, never model weights.** Its job is
  structural -- splitting, tagging, and tokenizing -- with no `.generate()`
  call anywhere, so downloading/loading the full 7B checkpoint for that role
  would be pure waste.
- **The "bypass the tokenizer entirely" instruction is taken literally.**
  Agent 2 and Agent 3 never call their own tokenizer on their *input*. That
  means whatever instruction each agent needs (e.g. "write a technical
  evaluation of the section above") has to already be baked into the token
  array the upstream agent produced -- see `PROTOCOL_ENGINEER_CONTINUATION_CUE`
  in `agent_1_architect.py` and `EDGE_ANALYST_CONTINUATION_CUE` in
  `agent_2_protocol_eval.py`.
- **Tokenizer equivalence is checked at runtime, not assumed.** See
  `utils/env_checks.verify_tokenizer_equivalence` -- it fails loudly, naming
  the exact models and fields that disagree, rather than letting a
  vocabulary mismatch surface later as inexplicably garbled generations.
- **`/dev/shm` capacity is checked before any model loads.** Token arrays
  here are KB-scale, so this is a non-issue in practice, but
  `token_manager.check_shm_capacity` fails fast instead of silently
  overflowing if a future document is much larger than tmpfs can hold.
- **No custom CUDA/kernel work.** This pipeline is orchestration around
  `transformers`' existing `model.generate(input_ids=...)` API -- there is
  no hand-written GPU kernel here, and none was needed.

## What this repo does not claim

- The tagging that decides what Agent 2 even looks at is a **keyword
  regex**, not a learned classifier. That's a feature for this repo's
  purposes (deterministic, auditable, no model call needed before the real
  models even load) -- but don't mistake it for semantic understanding of
  the document.
- **Tokenizer equivalence is checked for the exact three checkpoints this
  repo pins**, at the versions available when this was written. It is not a
  standing guarantee about the Qwen2.5-Coder family in general, forever --
  it's a runtime check specifically so that broader claim never has to be
  taken on faith either.
- The percentage reduction reported above is specific to this document's
  block sizes and this hardware; re-running against a very different
  document length or GPU will shift the exact numbers (see "Why the
  reduction differs by model size" above for why it does not scale
  linearly or indefinitely).

## License

No license file is included in this snapshot. If you plan to reuse this
code, please check with the repository owner about licensing terms before
doing so.
