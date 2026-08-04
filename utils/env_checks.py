"""Pre-execution precondition checks for the OKF pipeline.

Implements two independent categories of "fail fast, before any model
loads" checks: `verify_tokenizer_equivalence` and `verify_shm_and_gpu`. The
whole "Direct Token Ingestion" strategy (downstream agents feeding an
upstream agent's token-ID arrays straight into their own embedding layers)
is only correct if all three models resolve the exact same integer ->
subword mapping. Qwen2.5-Coder-7B/3B/1.5B-Instruct differ in `hidden_size`
(which is exactly why KV-cache sharing is structurally impossible -- the
cache's shape is derived directly from that number) but are documented to
share one BPE vocabulary across the family -- this module turns that
"documented, but externally-sourced" claim into a runtime-verified guarantee
instead of an assumption a pipeline silently trusts.

Every function here is meant to run to completion (or raise) *before* any
agent script loads a model for real inference work, so a misconfiguration is
caught in seconds, not after minutes of downloading/loading a 7B checkpoint.
"""

from __future__ import annotations

import torch
from transformers import AutoTokenizer

from utils import token_manager

# The exact three checkpoints this pipeline is locked to. Centralized here as
# the single source of truth for "which models must agree" so agent scripts
# and this module can't silently drift to checking a different set than the
# one actually loaded at runtime.
PIPELINE_MODEL_IDS: tuple[str, str, str] = (
    "Qwen/Qwen2.5-Coder-7B-Instruct",
    "Qwen/Qwen2.5-Coder-3B-Instruct",
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
)

# A conservative per-run shm budget estimate for check_shm_capacity(): this
# pipeline's real token arrays are only KB-scale (a handful of Markdown
# sections' worth of tokens, each int64 token costing 8 bytes), so 4 MiB is
# already a generous safety margin against the actual expected usage, while
# still being small enough to comfortably fit inside a typical Linux
# default tmpfs allocation (often sized to roughly half of physical RAM).
ESTIMATED_SHM_BUDGET_BYTES: int = 4 * 1024 * 1024

# The largest model in the pipeline (7B, bf16) needs roughly 14 GB of
# weights plus activation/KV-cache headroom; 16 GB is used as the go/no-go
# threshold for verify_shm_and_gpu() below, giving a reasonable margin for a
# single GPU that is also running other workloads, while still catching a
# genuinely memory-starved GPU before an agent script wastes minutes
# downloading a checkpoint it can't actually load.
MINIMUM_REQUIRED_FREE_GPU_MEMORY_BYTES: int = 16 * 1024 * 1024 * 1024


def verify_tokenizer_equivalence(
    model_ids: tuple[str, ...] = PIPELINE_MODEL_IDS,
) -> None:
    """Assert all pipeline models share one identical BPE vocabulary.

    Loads each model's tokenizer (fast, config-only download -- tokenizer
    files are a few MB, not the multi-GB model weights) and compares:
    (1) vocab_size, (2) the full token-string -> id vocabulary mapping, and
    (3) the special-tokens map (e.g. eos/pad/bos). Any mismatch means a
    token ID saved by one model's tokenizer would decode to a *different*
    subword under another model -- a vocabulary-level version of the same
    "byte-order/misalignment" garbage-output failure mode the benchmark
    script's semantic-fidelity check is designed to catch, except caused by
    a vocabulary mismatch rather than a serialization bug.

    Raises:
        RuntimeError: naming the specific model(s) and field(s) that
            diverge, if any pair of tokenizers disagrees.
    """
    # Guard clause: this check is meaningless (and the loop below would
    # divide-by-zero-style fail trying to compare "the first tokenizer" to
    # nothing) if fewer than 2 models are given -- fail with a clear message
    # naming the actual misuse rather than an obscure IndexError later.
    if len(model_ids) < 2:
        raise ValueError(
            "verify_tokenizer_equivalence needs at least 2 model_ids to "
            f"compare against each other, got {model_ids!r}."
        )

    # Loading every tokenizer up front (into a dict keyed by model_id) rather
    # than comparing them pairwise-while-streaming keeps the comparison loop
    # below simple and lets a failure message reference every model's
    # concrete field value at once, not just "tokenizer N differs from
    # tokenizer N-1" (which would misreport a 3-way mismatch as if it were
    # 2-way).
    loaded_tokenizers = {
        model_id: AutoTokenizer.from_pretrained(model_id) for model_id in model_ids
    }

    # The first model_id in the tuple (the Architect agent) is used as the
    # reference point every other tokenizer must match -- the Architect is
    # the one that actually produces the token arrays every downstream
    # agent consumes, so its vocabulary is the ground truth this check
    # protects.
    reference_model_id = model_ids[0]
    reference_tokenizer = loaded_tokenizers[reference_model_id]
    reference_vocab_size = reference_tokenizer.vocab_size

    # get_vocab() returns the complete {token_string: token_id} mapping as a
    # plain dict; comparing these dicts for equality is the strongest
    # possible check that two tokenizers agree, strictly stronger than
    # comparing vocab_size alone (two tokenizers could coincidentally share
    # a vocab_size while mapping different strings to the same integers).
    reference_vocab = reference_tokenizer.get_vocab()

    for candidate_model_id in model_ids[1:]:
        candidate_tokenizer = loaded_tokenizers[candidate_model_id]

        # vocab_size is checked first (and separately from the full-vocab
        # comparison below) purely so a mismatch here produces a short,
        # immediately-readable error naming the two integers that disagree,
        # instead of forcing whoever is debugging this to diff two
        # ~150,000-entry dicts by hand to find that the sizes alone differ.
        if candidate_tokenizer.vocab_size != reference_vocab_size:
            raise RuntimeError(
                f"Tokenizer vocab_size mismatch: {reference_model_id} has "
                f"vocab_size={reference_vocab_size}, but {candidate_model_id} "
                f"has vocab_size={candidate_tokenizer.vocab_size}. Token IDs "
                "produced by one are not safe to feed into the other's "
                "embedding layer."
            )

        # Full dict equality (`!=` on two Python dicts compares every key
        # and value) is the load-bearing assertion: it is the only check
        # that would catch two tokenizers that happen to have identical
        # sizes but a shuffled id assignment for even a single subword.
        if candidate_tokenizer.get_vocab() != reference_vocab:
            raise RuntimeError(
                f"Tokenizer vocabulary mismatch between {reference_model_id} "
                f"and {candidate_model_id}: at least one token string maps "
                "to a different integer id between the two. Direct token "
                "injection across these models would silently corrupt "
                "downstream generations."
            )

        # Special tokens (eos/bos/pad/unk) are checked separately from the
        # main vocabulary because a model's chat template and stopping
        # behavior depend on these exact strings/ids matching too -- a
        # correct main vocabulary with a divergent EOS id, for example,
        # would make a downstream agent's generate() call fail to stop at
        # the boundary Agent 1 intended.
        if candidate_tokenizer.special_tokens_map != reference_tokenizer.special_tokens_map:
            raise RuntimeError(
                f"Special-tokens map mismatch between {reference_model_id} "
                f"({reference_tokenizer.special_tokens_map}) and "
                f"{candidate_model_id} ({candidate_tokenizer.special_tokens_map})."
            )


def verify_shm_and_gpu(
    estimated_shm_bytes: int = ESTIMATED_SHM_BUDGET_BYTES,
    minimum_free_gpu_bytes: int = MINIMUM_REQUIRED_FREE_GPU_MEMORY_BYTES,
) -> None:
    """Fail fast if /dev/shm or GPU memory can't support this pipeline run.

    Covers the two pre-execution checks that are not tokenizer-related:
    shm capacity, and enough free GPU memory to actually load the largest
    of the three models this pipeline downloads on first run.

    Raises:
        RuntimeError: via token_manager.check_shm_capacity if /dev/shm is
            too small, or directly here if CUDA is unavailable or too little
            GPU memory is free.
    """
    # Delegates to token_manager's own capacity check rather than
    # re-implementing the shutil.disk_usage() logic here -- this module is
    # about *orchestrating* pre-execution checks, not duplicating the
    # low-level shm accounting that token_manager.py already owns.
    token_manager.check_shm_capacity(estimated_shm_bytes)

    # Guard clause: every downstream call in this pipeline (model_loader.load,
    # every agent script) assumes a CUDA device is present -- surfacing that
    # assumption's failure here, with a specific message, is far more useful
    # than letting it manifest later as a generic "CUDA error" deep inside
    # `AutoModelForCausalLM.from_pretrained(...).to("cuda")`.
    if not torch.cuda.is_available():
        raise RuntimeError(
            "torch.cuda.is_available() is False -- this pipeline requires "
            "an NVIDIA GPU with a working CUDA runtime; none was detected."
        )

    # torch.cuda.mem_get_info() returns (free_bytes, total_bytes) for the
    # current device, sourced directly from the CUDA driver rather than from
    # any PyTorch-side allocator cache -- it reflects exactly what a fresh
    # `cudaMalloc` for a new model's weights would actually see, including
    # memory already claimed by any other process sharing the same GPU.
    free_gpu_bytes, _total_gpu_bytes = torch.cuda.mem_get_info()

    if free_gpu_bytes < minimum_free_gpu_bytes:
        raise RuntimeError(
            f"Only {free_gpu_bytes / (1024**3):.1f} GB free on the GPU, but "
            f"this pipeline's largest model needs at least "
            f"{minimum_free_gpu_bytes / (1024**3):.1f} GB headroom to load "
            "safely alongside its own KV cache and activations."
        )
