"""Model loading and generation utilities shared by every agent in the pipeline.

Gives each agent script exactly two entry points into an LLM:
`generate_from_text` (the naive, tokenizer-in-the-loop baseline) and
`generate_from_token_ids` (the "Direct Token Ingestion" path -- feeding a
pre-computed token-ID array straight into the model, skipping the CPU
tokenizer entirely). Both funnel into the same private
`_generate_and_measure_ttft` helper so the only real difference between the
baseline and the optimized path -- whether the CPU BPE tokenizer ran before
`model.generate()` -- is isolated to exactly the few lines that build
`input_ids`, which is what makes a Time-to-First-Token comparison between the
two paths an apples-to-apples measurement rather than an accidental artifact
of two differently-shaped code paths.
"""

from __future__ import annotations

# threading.Thread lets model.generate() run in the background while the
# main thread drains TextIteratorStreamer -- this is the standard
# `transformers` pattern for measuring true token-by-token latency, since
# `.generate()` itself is a single blocking call that only returns once *all*
# requested tokens exist, which would make "time to first token" unmeasurable
# without an approach like this one.
import threading

# time.perf_counter() (not time.time()) is used for every timing measurement
# in this module: it is a monotonic clock unaffected by system clock
# adjustments (NTP steps, etc.), which matters for a latency measurement that
# needs to be trustworthy down to single-digit milliseconds.
import time

# No HF_HOME override is set here: `transformers`/`huggingface_hub` already
# fall back to `~/.cache/huggingface` on their own, and respecting whatever
# the environment already has (including "unset", i.e. the library default)
# is what lets this module behave identically on a laptop, a CI runner, or a
# shared GPU box -- a deployment-specific cache path belongs in that
# environment's own configuration (a `.env` file, a shell profile, a
# container's Dockerfile), never hardcoded into library code that other
# people's environments will also execute.
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

# A small, fixed generation budget keeps every timed comparison's wall-clock
# time dominated by the thing that actually matters here (tokenizer overhead
# before the first token) rather than by how many tokens a particular
# greedy-decoded sequence happens to produce before hitting EOS.
DEFAULT_MAX_NEW_TOKENS: int = 64


def load(
    model_id: str, torch_dtype: torch.dtype = torch.bfloat16
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load one agent's tokenizer + model pair onto the GPU.

    Args:
        model_id: Hugging Face repo id, e.g. "Qwen/Qwen2.5-Coder-7B-Instruct".
        torch_dtype: compute dtype for the model weights/activations; bf16 is
            the default because modern NVIDIA GPUs (Ampere and later) support
            it natively (`torch.cuda.is_bf16_supported() == True`), and,
            unlike fp16, it shares fp32's exponent range -- avoiding the
            overflow/underflow tuning fp16 sometimes needs for
            attention-heavy architectures.

    Returns:
        (model, tokenizer) ready for either generate_from_text() or
        generate_from_token_ids() below.
    """
    # use_fast=True (the AutoTokenizer default) selects the Rust-backed
    # tokenizers implementation -- relevant here specifically because it is
    # the CPU-bound cost this whole pipeline's optimization strategy exists
    # to let Agents 2/3 skip; loading the same fast tokenizer for the
    # baseline path keeps the Metric 1 comparison fair (fast-vs-fast, not
    # fast-bypass-vs-slow-python-tokenizer).
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # Guard clause: several Qwen checkpoints ship without a dedicated PAD
    # token in their tokenizer config (only EOS is defined), because they are
    # trained/served as pure decoder-only causal LMs where padding is only
    # needed for *batched* generation. This pipeline always builds
    # single-sequence batches (batch size 1), so aliasing pad to eos is safe
    # and avoids a `ValueError: Asking to pad but the tokenizer does not have
    # a padding token` if a future change ever batches requests.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # low_cpu_mem_usage=True streams weights directly into their final dtype
    # during load instead of materializing a full fp32 copy in host RAM
    # first and casting afterward -- with 3 different model sizes loaded
    # sequentially across 3 separate agent processes, this keeps each
    # process's peak host-RAM footprint proportional to that one model's
    # size, not to the largest possible intermediate representation.
    # `dtype=` (not the older `torch_dtype=`) is the current transformers
    # 4.57 kwarg name -- `torch_dtype=` still works but emits a
    # FutureWarning, and this codebase avoids relying on soon-to-be-removed
    # APIs per the "production-grade code" style requirement.
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch_dtype, low_cpu_mem_usage=True
    )

    # Explicit `.to("cuda")` rather than `device_map="cuda"`: device_map
    # engages `accelerate`'s multi-device dispatch/offload machinery, which
    # is unnecessary complexity for this pipeline's actual deployment shape
    # (one full model per single-GPU process, never split across devices) --
    # a plain `.to()` call is the simplest thing that is still correct here.
    model = model.to("cuda")

    # .eval() disables dropout and any other train-mode-only layers; this
    # pipeline never trains or fine-tunes, and leaving the model in the
    # default train() mode would silently make token-injection outputs
    # nondeterministic between runs even under greedy decoding, muddying the
    # exact byte-for-byte reproducibility Metric 2 wants to sanity-check.
    model.eval()

    return model, tokenizer


def _generate_and_measure_ttft(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    wall_clock_start: float,
    max_new_tokens: int,
) -> tuple[str, float, float]:
    """Shared generation core: streams tokens and times the first one.

    Private helper (leading underscore) -- callers should go through
    generate_from_text()/generate_from_token_ids() below, which are
    responsible for deciding how much preprocessing work happens *before*
    `wall_clock_start` is captured (that decision is exactly what makes the
    Metric 1 comparison meaningful).

    Args:
        input_ids: already-batched (shape [1, seq_len]) token ID tensor,
            already moved to model.device by the caller.
        attention_mask: matching [1, seq_len] mask, all-ones for this
            pipeline since every request here is a single unpadded sequence.
        wall_clock_start: a `time.perf_counter()` timestamp captured by the
            caller -- passed in (rather than taken fresh inside this
            function) so the caller controls whether tokenizer-encode time
            is included in the reported time-to-first-token.
        max_new_tokens: generation budget; see DEFAULT_MAX_NEW_TOKENS.

    Returns:
        (generated_text, time_to_first_token_seconds, total_generation_seconds)
    """
    # skip_prompt=True stops the streamer from yielding the echoed input
    # tokens back out -- without it, the "first token" this function
    # measures would actually be the last token of the *prompt*, which
    # `.generate()` can emit near-instantly since no forward pass is needed
    # to echo an input the model was already given, silently invalidating
    # the whole TTFT measurement.
    # skip_special_tokens=True keeps the returned text human-readable for
    # Metric 2's coherence spot-check, since raw special tokens (e.g.
    # <|endoftext|>) are not part of what a human/heuristic would judge as
    # "coherent generated text".
    text_streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )

    # do_sample=False (greedy decoding) is used instead of temperature-based
    # sampling so that, given identical input_ids, both the baseline and
    # token-injection paths are deterministic -- any output difference
    # between them is then attributable only to a real bug (e.g. the
    # byte-order/misalignment failure mode Metric 2 warns about), never to
    # sampling-seed noise.
    generation_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        streamer=text_streamer,
        pad_token_id=tokenizer.pad_token_id,
    )

    # model.generate() is launched on a background thread because it is a
    # single blocking call that only returns after every requested token has
    # been produced -- running it inline would mean the main thread could
    # never observe the *first* token's arrival time separately from the
    # *last* token's, making a TTFT measurement impossible.
    generation_thread = threading.Thread(
        target=model.generate, kwargs=generation_kwargs, daemon=True
    )
    generation_thread.start()

    # first_token_wall_clock stays None until the streamer yields its first
    # chunk; using None (rather than e.g. 0.0) as the "not yet observed"
    # sentinel avoids ever confusing "the first token arrived at t=0" with
    # "no token has arrived yet" if this function is ever called with
    # max_new_tokens=0 or against a model that produces only special tokens.
    first_token_wall_clock: float | None = None
    generated_text_chunks: list[str] = []

    # Iterating a TextIteratorStreamer blocks the calling thread until the
    # background generation thread pushes its next decoded chunk (or closes
    # the stream), which is exactly the synchronization primitive needed
    # here: no polling loop, no arbitrary sleep-and-check interval.
    for text_chunk in text_streamer:
        if first_token_wall_clock is None:
            first_token_wall_clock = time.perf_counter()
        generated_text_chunks.append(text_chunk)

    # .join() waits for the background thread to fully exit, guaranteeing
    # `total_generation_seconds` below reflects the complete generate() call
    # (including any post-loop cleanup inside `.generate()` itself), not just
    # the moment the streamer's iterator happened to stop yielding.
    generation_thread.join()

    wall_clock_end = time.perf_counter()

    # A NaN sentinel (rather than raising) is returned for the pathological
    # case of zero generated tokens (e.g. the model emitted EOS immediately):
    # the benchmark script logs this run's TTFT as unmeasurable rather than
    # crashing the entire comparison over one degenerate generation.
    time_to_first_token_seconds = (
        first_token_wall_clock - wall_clock_start
        if first_token_wall_clock is not None
        else float("nan")
    )
    total_generation_seconds = wall_clock_end - wall_clock_start

    return (
        "".join(generated_text_chunks),
        time_to_first_token_seconds,
        total_generation_seconds,
    )


def generate_from_text(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_text: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> tuple[str, float, float]:
    """Naive baseline: tokenizer.encode(prompt_text) then generate().

    This is the naive, string-prompt baseline the benchmark script measures
    the token-injection agents against -- it is intentionally NOT used
    anywhere in the real agent pipeline (the downstream agents always call
    generate_from_token_ids() instead); it exists solely so the benchmark
    script has a true apples-to-apples comparison point.
    """
    # The clock starts here, before tokenizer(...) runs, specifically so that
    # the CPU-bound BPE encoding cost this pipeline's optimization strategy
    # exists to avoid is *included* in this path's measured TTFT -- omitting
    # it would make the baseline look artificially fast and understate the
    # real savings token-injection provides.
    wall_clock_start = time.perf_counter()

    # return_tensors="pt" produces a batch-of-1 tensor directly (shape
    # [1, seq_len]), matching the shape generate_from_token_ids() below
    # builds manually via `.unsqueeze(0)` -- keeping both paths' tensor
    # shapes identical is what makes _generate_and_measure_ttft's downstream
    # behavior genuinely comparable between them.
    encoded_prompt = tokenizer(prompt_text, return_tensors="pt")

    # `.to(model.device)` (not a hardcoded "cuda") reads back whichever
    # device `load()` actually placed the model on, so this function keeps
    # working unmodified if a future change ever runs a model on CPU for a
    # quick local smoke test.
    input_ids = encoded_prompt["input_ids"].to(model.device)
    attention_mask = encoded_prompt["attention_mask"].to(model.device)

    return _generate_and_measure_ttft(
        model, tokenizer, input_ids, attention_mask, wall_clock_start, max_new_tokens
    )


def generate_from_token_ids(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    token_ids: torch.Tensor,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> tuple[str, float, float]:
    """Direct Token Ingestion: feed a pre-tokenized array straight to generate().

    This is the real optimization path: `token_ids` here comes from
    `utils.token_manager.load_token_array()`, i.e. an array a *previous*
    agent already produced by tokenizing text -- `tokenizer` is accepted as
    an argument only so this function can still supply `pad_token_id` and
    decode the *output* tokens back to text; `tokenizer.encode` /
    `tokenizer.__call__` are never invoked on the way in.

    Args:
        token_ids: 1-D LongTensor of input token IDs (as returned by
            utils.token_manager.load_token_array), still on CPU.
    """
    # The clock starts here, with no tokenizer call preceding it, which is
    # the entire point of the comparison against generate_from_text(): this
    # path's measured TTFT reflects only the GPU upload + forward-pass cost,
    # never any CPU BPE work, because none happened.
    wall_clock_start = time.perf_counter()

    # `.unsqueeze(0)` adds the batch dimension (shape [seq_len] ->
    # [1, seq_len]) that `.generate()` requires; `.to(model.device)` performs
    # the one PCIe host->GPU transfer this path still needs (the array itself
    # was already computed -- only its *location* changes here, never its
    # values), matching the input_ids shape/device generate_from_text() also
    # produces via `.to(model.device)` above.
    input_ids = token_ids.unsqueeze(0).to(model.device)

    # An explicit all-ones attention mask (rather than omitting it and
    # letting `.generate()` infer one) documents the invariant this pipeline
    # actually relies on: every token array in /dev/shm is a single
    # contiguous, unpadded sequence, never a padded batch.
    attention_mask = torch.ones_like(input_ids)

    return _generate_and_measure_ttft(
        model, tokenizer, input_ids, attention_mask, wall_clock_start, max_new_tokens
    )
