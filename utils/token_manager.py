"""Shared-memory serialization for token-ID arrays.

Owns the *only* boundary in this pipeline where integer token-ID arrays cross
from one agent's process memory into another's: a tmpfs-backed directory
under /dev/shm. Because /dev/shm is RAM-backed (not disk-backed), a write
here never incurs a disk seek/fsync -- that is the whole point of this
"tokenize once, hand off the integers" strategy: the Architect agent pays the
CPU tokenizer cost once, and every downstream agent pays only a RAM-speed
memcpy plus a GPU upload to reconstruct the exact same `input_ids` tensor
the Architect already computed, instead of re-running the Qwen BPE tokenizer
on raw text.

This module intentionally does NOT know anything about OKF Markdown or YAML
frontmatter (that lives in utils/okf_parser.py) -- it only knows how to get a
1-D integer array of token IDs safely into and out of shared memory.
"""

from __future__ import annotations

# shutil.disk_usage() reports the tmpfs mount's total/used/free bytes, which is
# how check_shm_capacity() answers "will this array actually fit" without
# guessing from the array's own size alone -- another process's orphaned
# arrays could already be eating into a tightly-provisioned tmpfs, since
# /dev/shm's size is a small, fixed fraction of RAM on many Linux systems
# rather than something that scales automatically with this pipeline's needs.
import shutil

# pathlib.Path is used everywhere below instead of raw strings so that path
# joins (`/`) are OS-correct and so callers get real Path objects back that
# they can pass straight into the OKF frontmatter's `token_pointer` field.
from pathlib import Path

# NumPy's `.npy` binary format is used (not Python's `struct` module) because
# its file header embeds dtype, shape, and byte-order (endianness) explicitly.
# A mismatch on any of those three would otherwise decode a saved token array
# into a completely different (but still valid-looking) sequence of integers
# on load -- self-describing headers turn that failure mode from a silent
# corruption into a loud, immediate exception if a future change ever
# mismatches dtype/shape assumptions.
import numpy as np

# torch.Tensor is the type Agent scripts actually pass to/receive from this
# module, since `model.generate(input_ids=...)` requires a torch.LongTensor,
# not a raw NumPy array -- so this module's public API speaks torch, and only
# drops to NumPy internally as the on-disk (on-shm) serialization format.
import torch

# Single shared root for every agent's token arrays in a pipeline run. Kept as
# a module-level constant (not a function default arg) so every agent script
# and utils/env_checks.py's capacity check reference the exact same path --
# duplicating this literal string in three files would risk one of them
# silently drifting and pointing agents at two different shm namespaces.
QWEN_TOKENS_SHM_DIR: Path = Path("/dev/shm/qwen_tokens")

# int64 (NumPy's default signed integer width, and torch's default for
# `LongTensor`) is used instead of a narrower int32 even though Qwen2.5's
# vocab_size (~151936) would fit in int32: matching torch.long's native width
# means `torch.from_numpy(...)` below produces a tensor already in the exact
# dtype `.generate(input_ids=...)` expects, with zero implicit cast -- casting
# would be another place a silent byte-width bug (the same class of bug Metric
# 2 warns about) could sneak in between save and load.
TOKEN_ARRAY_DTYPE = np.int64


def _ensure_shm_namespace_dir_exists() -> None:
    """Create QWEN_TOKENS_SHM_DIR if this is the first save in a pipeline run.

    Private (leading underscore) because callers should only ever need the
    public save/load/cleanup/check functions below -- directory bootstrapping
    is an implementation detail of "save", not something agents should have to
    remember to do themselves before their first save_token_array() call.
    """
    # parents=True: /dev/shm always exists on Linux (it's a standard tmpfs
    # mount), but the qwen_tokens/ subdirectory under it does not until the
    # first agent run creates it -- parents=True future-proofs this against
    # ever nesting the namespace one level deeper without a code change here.
    # exist_ok=True: multiple agents may call this defensively; a second
    # caller finding the directory already present is the expected common
    # case (Agent 2/3 both write into the same namespace Agent 1 created),
    # not an error.
    QWEN_TOKENS_SHM_DIR.mkdir(parents=True, exist_ok=True)


def save_token_array(token_ids: torch.Tensor, block_name: str) -> Path:
    """Serialize a 1-D tensor of token IDs to /dev/shm and return its path.

    Args:
        token_ids: 1-D integer tensor (as produced by a HF tokenizer's
            `.input_ids[0]`, or by a previous `load_token_array()` call being
            re-saved by a downstream agent under a new block_name).
        block_name: filesystem-safe identifier for this block (e.g.
            "block_003" or "agent2_eval_block_003"); becomes the `.npy`
            filename so the OKF frontmatter's `token_pointer` can name it.

    Returns:
        The absolute Path of the written `.npy` file, ready to be stored
        verbatim as the OKF `token_pointer` metadata value.
    """
    # Guard clause: a 2-D+ tensor here would almost always mean a caller
    # accidentally passed a batched `input_ids` (shape [1, seq_len]) straight
    # through without indexing `[0]` first -- failing loudly now is far
    # cheaper than debugging a shape-mismatch deep inside a downstream
    # model.generate() call three process-boundaries away.
    if token_ids.dim() != 1:
        raise ValueError(
            f"save_token_array expects a 1-D tensor, got shape "
            f"{tuple(token_ids.shape)} for block_name={block_name!r}; "
            "index batch dimension (e.g. tensor[0]) before saving."
        )

    # Bootstrap the shared namespace directory lazily on first use rather than
    # at import time, so importing this module never has filesystem side
    # effects (matters for unit-testing utils/ in isolation, see utils/__init__.py).
    _ensure_shm_namespace_dir_exists()

    # `.detach()` severs any autograd graph the tensor might be attached to
    # (token IDs are never differentiated against, but a caller could hand us
    # a tensor that came from somewhere requiring grad); `.cpu()` moves it off
    # the GPU because NumPy has no concept of a CUDA device; `.numpy()` then
    # gets a zero-copy view we immediately hand to np.save. Doing all three in
    # one chained call keeps the "why" comments co-located with the one line
    # they justify rather than scattered across three separate statements.
    token_ids_as_numpy_int64 = token_ids.detach().cpu().numpy().astype(TOKEN_ARRAY_DTYPE)

    # Destination path lives directly under the shared namespace; ".npy" is
    # appended explicitly rather than relying on np.save's own auto-append
    # behavior so the Path object we return to the caller (for the OKF
    # frontmatter) is guaranteed to exactly match the file actually written,
    # with no ambiguity about whether the extension got added twice.
    destination_path = QWEN_TOKENS_SHM_DIR / f"{block_name}.npy"

    # allow_pickle=False: token ID arrays are pure numeric data, and disabling
    # pickle support closes off an arbitrary-code-execution vector on load
    # (np.load with allow_pickle=True will happily deserialize and execute
    # pickled Python objects from a file -- unnecessary attack surface here).
    np.save(destination_path, token_ids_as_numpy_int64, allow_pickle=False)

    return destination_path


def load_token_array(pointer_path: Path) -> torch.Tensor:
    """Load a `.npy` token-ID array back into a torch.LongTensor.

    This is the exact function downstream agents call in place of
    `tokenizer(text).input_ids` -- it is the "bypass the CPU tokenizer" half
    of this pipeline's Direct Token Ingestion strategy.

    Args:
        pointer_path: the `token_pointer` value read out of an OKF file's
            YAML frontmatter by utils/okf_parser.read_okf().

    Returns:
        A 1-D torch.LongTensor, ready to be unsqueezed to a batch of 1 and
        passed as `model.generate(input_ids=...)`.
    """
    # Coerce to Path defensively: read_okf() returns the raw YAML scalar for
    # `token_pointer`, which PyYAML deserializes as a plain `str`, not a
    # pathlib.Path -- normalizing here means every call site downstream can
    # treat this function's contract as "accepts str or Path" without each
    # of them remembering to wrap the frontmatter value themselves.
    pointer_path = Path(pointer_path)

    # Guard clause: a missing token array means either an upstream agent
    # crashed after writing the OKF Markdown file but before writing the
    # `.npy` (a partial-write race), or `/dev/shm/qwen_tokens/` was cleaned up
    # by a previous run's cleanup_shm() while this OKF file still references
    # it. Either way, silently returning an empty tensor would let the
    # pipeline limp forward into a nonsensical generate() call -- surfacing
    # the missing-pointer problem immediately, with the exact path, is far
    # easier to debug than a downstream "model produced garbage" report.
    if not pointer_path.is_file():
        raise FileNotFoundError(
            f"token_pointer {pointer_path} does not exist -- the OKF file "
            "referencing it may be stale (its /dev/shm array was already "
            "cleaned up) or an upstream agent failed before writing it."
        )

    # allow_pickle=False mirrors save_token_array()'s write-side choice: this
    # file should only ever contain a plain int64 ndarray, and refusing to
    # unpickle arbitrary objects means a corrupted or tampered `.npy` fails
    # fast with a clear NumPy error instead of executing unknown code.
    token_ids_as_numpy_int64 = np.load(pointer_path, allow_pickle=False)

    # Defensive dtype assertion rather than a silent `.astype()` cast: if a
    # future code path ever wrote a different dtype into this namespace (e.g.
    # int32 from an unrelated tool), silently up-casting here would mask a
    # real bug instead of catching it at the load boundary where the actual
    # mismatch happened.
    if token_ids_as_numpy_int64.dtype != TOKEN_ARRAY_DTYPE:
        raise TypeError(
            f"{pointer_path} has dtype {token_ids_as_numpy_int64.dtype}, "
            f"expected {TOKEN_ARRAY_DTYPE}; refusing to silently cast since "
            "a dtype mismatch here is exactly the kind of byte-order/"
            "misalignment bug that produces garbage-looking-but-valid "
            "generations further downstream."
        )

    # torch.from_numpy() shares memory with the NumPy array (zero-copy) where
    # possible; since token IDs are read-only integers from this point
    # forward (never mutated in place by any agent), the shared-buffer
    # semantics are safe and avoid an unnecessary full-array copy.
    return torch.from_numpy(token_ids_as_numpy_int64)


def check_shm_capacity(required_bytes: int) -> None:
    """Fail loudly, before any model loads, if /dev/shm cannot fit an array.

    /dev/shm is frequently sized as a small, fixed fraction of total RAM on
    Linux systems (rather than growing automatically to fit whatever a
    workload needs), so this check exists to catch the case where either an
    unusually large input document or orphaned arrays from a prior crashed
    run have eaten into that budget, before sinking minutes into
    downloading/loading a multi-GB model only to fail on the first save.

    Args:
        required_bytes: the caller's best-effort estimate of total bytes it
            is about to write across all blocks for this run.
    """
    # /dev/shm always exists as a mount point on Linux even before the
    # qwen_tokens/ subdirectory is created, so disk_usage() against the
    # parent tmpfs mount is safe to call even on a completely fresh node.
    shm_mount_usage = shutil.disk_usage("/dev/shm")

    # A fixed safety margin (rather than checking `free_bytes >= required_bytes`
    # exactly) is subtracted because tmpfs free space can be consumed
    # concurrently by unrelated processes on a shared machine between this
    # check and the actual np.save() calls that follow it; 1 MiB comfortably
    # covers this pipeline's KB-scale token arrays without materially
    # shrinking whatever budget is actually available.
    safety_margin_bytes = 1 * 1024 * 1024

    if shm_mount_usage.free < required_bytes + safety_margin_bytes:
        raise RuntimeError(
            f"/dev/shm has only {shm_mount_usage.free} bytes free, but this "
            f"run needs an estimated {required_bytes} bytes (plus a "
            f"{safety_margin_bytes}-byte safety margin). Total tmpfs size is "
            f"{shm_mount_usage.total} bytes -- run cleanup_shm() to clear "
            "orphaned arrays from a previous crashed run, or increase the "
            "tmpfs mount size."
        )


def cleanup_shm() -> None:
    """Remove the entire QWEN_TOKENS_SHM_DIR tree after a pipeline run.

    Implements the "Cleanup Verification: Ensure /dev/shm/qwen_tokens/ is
    properly cleared of orphaned arrays after pipeline execution to prevent
    memory leaks" acceptance criterion. tmpfs pages are backed by RAM (not
    swap-only), so leaving orphaned arrays behind after every run would slowly
    consume the node's memory budget across repeated pipeline invocations --
    unlike a tmp directory on disk, this "leak" competes directly with the
    same physical RAM the GPU host process and OS page cache also need.
    """
    # ignore_errors=False (the default) is used deliberately here, in
    # contrast to a common "best effort cleanup" pattern: silently swallowing
    # a permissions error or a busy-file error would defeat the entire
    # purpose of this function being a *verifiable* acceptance-criterion step
    # rather than a fire-and-forget convenience call.
    if QWEN_TOKENS_SHM_DIR.exists():
        shutil.rmtree(QWEN_TOKENS_SHM_DIR)

    # Post-condition assertion: re-check existence after the rmtree call so
    # that any silent partial-failure (e.g. a concurrent writer recreating
    # the directory mid-cleanup on a shared node) is caught here, at the one
    # place whose entire job is to guarantee this exact invariant, rather
    # than surfacing later as a confusing leftover-array bug in a future run.
    if QWEN_TOKENS_SHM_DIR.exists():
        raise RuntimeError(
            f"cleanup_shm() ran but {QWEN_TOKENS_SHM_DIR} still exists -- "
            "a concurrent process may be writing into the shared namespace."
        )
