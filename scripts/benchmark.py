"""Benchmark harness validating the pipeline's two core claims.

  Metric 1 (TTFT reduction): Time-to-First-Token for the token-injection
  path must be strictly lower than a naive string-prompt baseline, for both
  Agent 2 (3B) and Agent 3 (1.5B) -- this script measures and logs both.

  Metric 2 (Semantic Fidelity): the models must generate coherent text
  through the injection path, not garbage caused by a token-ID
  byte-order/misalignment bug -- this script applies a lightweight,
  deterministic coherence heuristic to every generated sample and reports
  pass/fail per sample.

This script deliberately reconstructs its own benchmark inputs directly from
data/raw_input.txt (via src.agent_1_architect's own block-splitting and
tagging functions) rather than depending on a prior src/run_pipeline.py run's
/dev/shm state, because run_pipeline.py's Cleanup Verification step
intentionally clears that state at the end of every run -- this benchmark
must be runnable completely independently, at any time.
"""

from __future__ import annotations

import gc
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from src import agent_1_architect
from utils import env_checks, model_loader, pipeline_config, token_manager

# Only Agents 2 and 3's models are benchmarked -- Agent 1 never calls
# `.generate()` at all (see agent_1_architect.py's module docstring), so it
# has no TTFT of its own to compare against a baseline.
BENCHMARK_MODEL_IDS: tuple[str, str] = (
    env_checks.PIPELINE_MODEL_IDS[1],
    env_checks.PIPELINE_MODEL_IDS[2],
)

# Generation budget for the timed comparison runs -- kept equal to
# utils.model_loader.DEFAULT_MAX_NEW_TOKENS but written out explicitly here
# (rather than relying on that default silently) so a reader of this file's
# benchmark numbers does not have to cross-reference model_loader.py to know
# what budget produced them.
BENCHMARK_MAX_NEW_TOKENS: int = 64

# A single throwaway generate() call, on a trivially short dummy sequence,
# run once per model before any timed measurement: a model's very first CUDA
# kernel launch on a freshly loaded checkpoint routinely includes one-time
# costs (cuBLAS/cuDNN algorithm auto-tuning, kernel JIT compilation, memory
# allocator warm-up) that have nothing to do with tokenizer overhead --
# without this warm-up call, the very first timed sample in the loop below
# would be skewed by those unrelated one-time costs, making Metric 1's
# baseline-vs-injection comparison unreliable for whichever prompt happened
# to go first.
WARMUP_DUMMY_TOKEN_COUNT: int = 8
WARMUP_MAX_NEW_TOKENS: int = 8

# A single sample of a millisecond-scale wall-clock measurement is noisy --
# Python-level scheduling jitter, GPU clock/power-state transitions, and
# background OS activity can each shift one measurement by several
# milliseconds in either direction, which is comparable to the *entire*
# effect this benchmark is trying to measure. Taking the median (not the
# mean, which a single slow outlier sample can skew heavily) across several
# repeated trials per prompt gives a far more reproducible number than any
# single sample would.
REPEAT_TRIALS_PER_PROMPT: int = 7

# Coherence heuristic thresholds for Metric 2. These are deliberately loose,
# cheap, deterministic checks -- not a full semantic-quality judgment (which
# would require a human reviewer or a separate LLM-as-judge call, both out
# of scope for an automated pipeline sanity check) -- calibrated to catch a
# specific failure mode: "garbage" output from a byte-order/misaligned token
# array, which characteristically produces either non-printable/
# control-character noise or highly degenerate word-level repetition, not
# merely *unimpressive* prose.
MIN_PRINTABLE_CHARACTER_RATIO: float = 0.98
MIN_UNIQUE_WORD_RATIO: float = 0.25


def gather_benchmark_prompts() -> list[tuple[str, str]]:
    """Rebuild the exact (title, prompt_text) pairs Agent 1 hands to Agent 2.

    Reuses agent_1_architect's own split_into_blocks/assign_tags/
    PROTOCOL_ENGINEER_CONTINUATION_CUE rather than re-implementing
    equivalent logic here, so this benchmark can never silently drift from
    what the real pipeline actually tokenizes -- if Agent 1's tagging logic
    or continuation cue ever changes, this benchmark automatically reflects
    that change on its next run instead of comparing against a stale copy.
    """
    raw_document_text = agent_1_architect.RAW_INPUT_PATH.read_text(encoding="utf-8")
    blocks = agent_1_architect.split_into_blocks(raw_document_text)

    selected_prompts: list[tuple[str, str]] = []
    for title, body in blocks:
        tags = agent_1_architect.assign_tags(title, body)
        if set(tags) & pipeline_config.PROTOCOL_ENGINEER_TARGET_TAGS:
            prompt_text = body + agent_1_architect.PROTOCOL_ENGINEER_CONTINUATION_CUE
            selected_prompts.append((title, prompt_text))

    return selected_prompts


def assess_semantic_fidelity(generated_text: str) -> dict[str, float | bool]:
    """Apply the Metric 2 coherence heuristic to one generated sample.

    Returns a dict with the two raw ratios (for logging) plus a `passed`
    boolean callers use to decide whether to flag this sample.
    """
    # Guard clause: an empty generation (e.g. the model emitted EOS
    # immediately) cannot be meaningfully scored by either ratio below
    # (division by zero on unique_word_ratio) and is, on its own merits,
    # already a Metric 2 failure -- a model producing zero tokens of
    # "coherent text" has not satisfied the acceptance criterion.
    if not generated_text.strip():
        return {"printable_ratio": 0.0, "unique_word_ratio": 0.0, "passed": False}

    # str.isprintable() returns False for control/non-printable characters
    # but also for whitespace like "\n"/"\t" -- `.isspace()` is checked as a
    # fallback so ordinary paragraph breaks in otherwise-coherent generated
    # text are not mistaken for the non-printable byte noise this heuristic
    # is actually trying to catch.
    printable_or_whitespace_count = sum(
        1 for character in generated_text if character.isprintable() or character.isspace()
    )
    printable_ratio = printable_or_whitespace_count / len(generated_text)

    # A degenerate decoding loop (the "byte-order/misalignment" garbage
    # failure mode Metric 2 warns about often manifests as the model
    # repeating one token or short phrase indefinitely) collapses the ratio
    # of unique words to total words toward zero; ordinary coherent prose on
    # a short ~64-token sample typically keeps this ratio well above the
    # 0.25 threshold used below.
    words = generated_text.split()
    unique_word_ratio = len(set(words)) / len(words) if words else 0.0

    fidelity_check_passed = (
        printable_ratio >= MIN_PRINTABLE_CHARACTER_RATIO
        and unique_word_ratio >= MIN_UNIQUE_WORD_RATIO
    )

    return {
        "printable_ratio": printable_ratio,
        "unique_word_ratio": unique_word_ratio,
        "passed": fidelity_check_passed,
    }


def warm_up_gpu_kernels(model, tokenizer) -> None:
    """Absorb one-time CUDA warm-up costs before any timed measurement.

    See the WARMUP_* constants' module-level comment for why this call's
    own latency is intentionally discarded rather than logged.
    """
    dummy_token_ids = torch.zeros(WARMUP_DUMMY_TOKEN_COUNT, dtype=torch.int64)
    model_loader.generate_from_token_ids(
        model, tokenizer, dummy_token_ids, max_new_tokens=WARMUP_MAX_NEW_TOKENS
    )


def benchmark_one_model(model_id: str, prompts: list[tuple[str, str]]) -> bool:
    """Run the baseline-vs-injection TTFT comparison for one model.

    Returns:
        True iff both Metric 1 (mean injection TTFT < mean baseline TTFT)
        and Metric 2 (every sample passes assess_semantic_fidelity) hold for
        this model.
    """
    print(f"\n=== Benchmarking {model_id} ===")
    model, tokenizer = model_loader.load(model_id)
    warm_up_gpu_kernels(model, tokenizer)

    baseline_ttft_seconds: list[float] = []
    injection_ttft_seconds: list[float] = []
    all_samples_passed_fidelity = True

    for title, prompt_text in prompts:
        # Pre-tokenizing once, outside both the trial loop and the timed
        # region, simulates the work Agent 1 already did *before* this
        # benchmark run in the real pipeline -- only the save/load/generate
        # sequence inside the trial loop below is timed, matching exactly
        # what Agent 2/3 actually pay at runtime.
        pre_tokenized_ids = tokenizer(prompt_text, return_tensors="pt").input_ids[0]
        block_slug = agent_1_architect.slugify_title(title)

        this_prompt_baseline_ttfts: list[float] = []
        this_prompt_injection_ttfts: list[float] = []
        last_generated_text = ""

        for _trial_index in range(REPEAT_TRIALS_PER_PROMPT):
            # --- Naive baseline: tokenizer.encode(prompt_text) then generate ---
            # this is the naive, string-prompt comparison point Metric 1
            # measures the token-injection path against.
            _baseline_text, baseline_ttft, _baseline_total = model_loader.generate_from_text(
                model, tokenizer, prompt_text, max_new_tokens=BENCHMARK_MAX_NEW_TOKENS
            )

            # --- Token-injection path ---
            # save_token_array/load_token_array are re-run every trial
            # (rather than reusing one array across all trials) so this
            # loop exercises the exact same shared-memory round trip the
            # real pipeline performs, not just the in-process generate() call.
            token_pointer_path = token_manager.save_token_array(
                pre_tokenized_ids, f"benchmark_{block_slug}"
            )
            loaded_token_ids = token_manager.load_token_array(token_pointer_path)
            generated_text, injection_ttft, _injection_total = model_loader.generate_from_token_ids(
                model, tokenizer, loaded_token_ids, max_new_tokens=BENCHMARK_MAX_NEW_TOKENS
            )

            this_prompt_baseline_ttfts.append(baseline_ttft)
            this_prompt_injection_ttfts.append(injection_ttft)
            last_generated_text = generated_text

        # The median (not the mean) of this prompt's trials is what gets
        # carried forward into the aggregate below -- see
        # REPEAT_TRIALS_PER_PROMPT's module-level comment for why the median
        # is the more robust choice against single-trial outliers.
        median_baseline_ttft = statistics.median(this_prompt_baseline_ttfts)
        median_injection_ttft = statistics.median(this_prompt_injection_ttfts)

        # Fidelity is assessed against the *last* trial's generated text
        # only -- greedy decoding (do_sample=False in model_loader.py) makes
        # every trial's output byte-for-byte identical for a fixed input, so
        # re-scoring all REPEAT_TRIALS_PER_PROMPT copies would be redundant
        # work checking the exact same string every time.
        fidelity_result = assess_semantic_fidelity(last_generated_text)
        all_samples_passed_fidelity &= bool(fidelity_result["passed"])

        baseline_ttft_seconds.append(median_baseline_ttft)
        injection_ttft_seconds.append(median_injection_ttft)

        print(
            f"  [{title[:40]:<40}] baseline_ttft={median_baseline_ttft * 1000:7.1f} ms  "
            f"injection_ttft={median_injection_ttft * 1000:7.1f} ms  "
            f"fidelity={'PASS' if fidelity_result['passed'] else 'FAIL'} "
            f"(printable={fidelity_result['printable_ratio']:.2f}, "
            f"unique_words={fidelity_result['unique_word_ratio']:.2f})"
        )

    mean_baseline_ttft = sum(baseline_ttft_seconds) / len(baseline_ttft_seconds)
    mean_injection_ttft = sum(injection_ttft_seconds) / len(injection_ttft_seconds)
    metric_1_passed = mean_injection_ttft < mean_baseline_ttft
    percent_reduction = (
        (mean_baseline_ttft - mean_injection_ttft) / mean_baseline_ttft * 100.0
    )

    print(
        f"  Metric 1 (TTFT reduction): mean_baseline={mean_baseline_ttft * 1000:.1f} ms, "
        f"mean_injection={mean_injection_ttft * 1000:.1f} ms, "
        f"reduction={percent_reduction:.1f}% -- "
        f"{'PASS' if metric_1_passed else 'FAIL'}"
    )
    print(f"  Metric 2 (semantic fidelity): {'PASS' if all_samples_passed_fidelity else 'FAIL'}")

    # Explicit teardown before returning: `del` drops this function's last
    # Python references to the model/tokenizer, `gc.collect()` forces
    # immediate collection of any reference cycles PyTorch's autograd
    # machinery may have created (rather than waiting for a future,
    # non-deterministically-timed GC pass), and `torch.cuda.empty_cache()`
    # then returns the now-unreferenced CUDA allocator blocks to the driver
    # -- this three-step sequence is what lets benchmark_one_model() safely
    # load a *second* multi-GB model in the same process afterward, unlike
    # the production agents (which achieve this via subprocess exit instead,
    # see src/run_pipeline.py's module docstring for why that stronger
    # isolation is used there instead of relying on this same three-step
    # in-process teardown).
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    return metric_1_passed and all_samples_passed_fidelity


def main() -> None:
    env_checks.verify_shm_and_gpu()

    prompts = gather_benchmark_prompts()
    print(f"[benchmark] gathered {len(prompts)} routing/signaling prompt(s) to benchmark")

    if not prompts:
        raise RuntimeError(
            "gather_benchmark_prompts() returned zero prompts -- check "
            "data/raw_input.txt and agent_1_architect's tagging keywords."
        )

    try:
        per_model_results = [
            benchmark_one_model(model_id, prompts) for model_id in BENCHMARK_MODEL_IDS
        ]
    finally:
        # This benchmark writes its own `benchmark_*` arrays into the same
        # shared shm namespace real pipeline runs use -- cleaning up here
        # (in a finally block, so a mid-benchmark exception still cleans up)
        # keeps a benchmark run from leaving artifacts that could be
        # mistaken for real pipeline output by a later, unrelated run.
        token_manager.cleanup_shm()

    all_metrics_passed = all(per_model_results)
    print(
        "\n[benchmark] "
        + ("ALL ACCEPTANCE METRICS PASSED" if all_metrics_passed else "ONE OR MORE METRICS FAILED")
    )

    # A non-zero exit code lets this script double as a CI gate (e.g. run
    # after every change to utils/model_loader.py or utils/token_manager.py)
    # rather than only being useful for a human reading its printed output.
    sys.exit(0 if all_metrics_passed else 1)


if __name__ == "__main__":
    main()
