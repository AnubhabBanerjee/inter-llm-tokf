"""Orchestrates the full 3-agent OKF pipeline end to end.

Runs the pre-execution checks, then Agents 1, 2, and 3 in strict sequence,
then a final shared-memory cleanup step -- tying together every module in
this repo into the one command an operator (or a CI job) actually runs.

Each agent is launched as its own **subprocess** (via `subprocess.run`),
never imported and called in-process. This is a deliberate architectural
choice, not an accident of convenience: a Python process only releases a
CUDA context's VRAM back to the driver when that process exits, so running
three different multi-GB models sequentially *in-process* would leak each
prior model's VRAM into the next agent's memory budget unless every caller
remembered to manually `del model; torch.cuda.empty_cache()` (and even that
is not always sufficient to fully reclaim CUDA context overhead). Subprocess
isolation makes VRAM release unconditional and automatic.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils import env_checks, token_manager

OKF_WORKSPACE_DIR: Path = REPO_ROOT / "okf_workspace"

# Absolute paths (not module names passed to `python -m`) are used for each
# agent script so `subprocess.run` never has to resolve Python's package
# search path itself -- combined with each agent script's own
# REPO_ROOT-based `sys.path` bootstrap, this makes every stage runnable
# identically whether launched by this orchestrator or invoked directly by
# a human debugging one stage in isolation.
AGENT_SCRIPT_PATHS: tuple[Path, ...] = (
    REPO_ROOT / "src" / "agent_1_architect.py",
    REPO_ROOT / "src" / "agent_2_protocol_eval.py",
    REPO_ROOT / "src" / "agent_3_latency_report.py",
)


def clear_okf_workspace() -> None:
    """Remove any `.md` files left over from a previous pipeline run.

    Without this, a second run against an unchanged data/raw_input.txt
    would produce byte-identical filenames (block ids are derived
    deterministically from section titles) and simply overwrite the old
    files -- which is *usually* harmless, but if a previous run crashed
    partway through and left a stale stage-2/stage-3 file whose upstream
    stage-1 block no longer exists (e.g. after editing raw_input.txt), that
    orphaned file would otherwise persist forever and could be picked up by
    Agent 3's unfiltered stage-2 scan in a future run.
    """
    if not OKF_WORKSPACE_DIR.is_dir():
        return

    # `.gitkeep` (see .gitignore) is preserved -- only the generated `.md`
    # artifacts are cleared, since removing `.gitkeep` would risk the
    # directory itself disappearing from git the next time it is committed.
    for stale_okf_file in OKF_WORKSPACE_DIR.glob("*.md"):
        stale_okf_file.unlink()


def run_agent_stage(script_path: Path) -> float:
    """Run one agent script as a subprocess; return its wall-clock seconds.

    Args:
        script_path: absolute path to the agent's `.py` entry point.

    Raises:
        subprocess.CalledProcessError: if the agent exits non-zero -- this
            propagates up to main()'s try/finally so cleanup_shm() still
            runs on the way out, but the pipeline itself is reported as
            failed rather than silently continuing to the next stage with
            incomplete upstream artifacts.
    """
    # `sys.executable` (not a bare "python"/"python3" string) guarantees the
    # subprocess uses the exact same Python interpreter (and therefore the
    # exact same installed package versions -- torch, transformers, etc.)
    # as this orchestrator itself, rather than whatever "python" happens to
    # resolve to first on $PATH.
    stage_start_time = time.perf_counter()
    subprocess.run([sys.executable, str(script_path)], check=True)
    return time.perf_counter() - stage_start_time


def main() -> None:
    pipeline_start_time = time.perf_counter()

    print("[run_pipeline] running pre-execution checks ...")
    # The full 3-way tokenizer-equivalence check (all of PIPELINE_MODEL_IDS
    # at once, the default argument) belongs here rather than being split
    # across the individual agents' narrower pairwise checks: this is the
    # one place that can assert the *entire* pipeline's correctness
    # precondition before committing to downloading/loading any model at
    # all, whereas each agent's own pairwise check only re-confirms the
    # specific pair it depends on, as a defense-in-depth measure for
    # standalone invocation.
    env_checks.verify_tokenizer_equivalence()
    env_checks.verify_shm_and_gpu()

    print("[run_pipeline] clearing stale okf_workspace/ artifacts ...")
    clear_okf_workspace()

    # cleanup_shm() here (before Agent 1 runs), not just at the end, handles
    # the case where a previous run crashed mid-pipeline and left orphaned
    # arrays behind -- starting from a known-empty shm namespace means this
    # run's own check_shm_capacity() call (inside verify_shm_and_gpu, above)
    # measured free space that is actually available to *this* run, not
    # space partially consumed by a dead run's leftovers.
    token_manager.cleanup_shm()

    stage_names = ("Agent 1 (Architect)", "Agent 2 (Protocol Engineer)", "Agent 3 (Edge Analyst)")

    try:
        # Sequential, not parallel: each stage's OKF output is the next
        # stage's required input (Agent 2 scans okf_workspace/ for Agent 1's
        # files; Agent 3 scans for Agent 2's), so running them out of order
        # or concurrently would have later stages racing against incomplete
        # upstream artifacts.
        for stage_name, script_path in zip(stage_names, AGENT_SCRIPT_PATHS):
            print(f"[run_pipeline] starting {stage_name} ({script_path.name}) ...")
            stage_elapsed_seconds = run_agent_stage(script_path)
            print(f"[run_pipeline] {stage_name} finished in {stage_elapsed_seconds:.1f}s")
    finally:
        # try/finally (not a plain sequential call after the loop) ensures
        # this cleanup step runs even if an earlier stage raised
        # subprocess.CalledProcessError -- an aborted pipeline run should
        # never be the reason orphaned arrays are left consuming shared,
        # RAM-backed tmpfs capacity.
        print("[run_pipeline] cleaning up /dev/shm/qwen_tokens/ ...")
        token_manager.cleanup_shm()

    total_elapsed_seconds = time.perf_counter() - pipeline_start_time
    final_report_count = len(list(OKF_WORKSPACE_DIR.glob("*_edge_report.md")))
    print(
        f"[run_pipeline] pipeline complete in {total_elapsed_seconds:.1f}s -- "
        f"{final_report_count} final report(s) in {OKF_WORKSPACE_DIR}"
    )


if __name__ == "__main__":
    main()
