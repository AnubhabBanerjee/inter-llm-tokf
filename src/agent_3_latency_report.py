"""Agent 3 -- "The Edge Analyst" (Qwen2.5-Coder-1.5B-Instruct).

The final, terminal stage of the pipeline, responsible for:
  1. Parsing the frontmatter of Agent 2's evaluation file(s).
  2. Direct Token Ingestion -- loading the token array(s) straight into
     this model's inference engine and generating the final edge latency
     and deployment optimization report.

As the terminal agent, Agent 3's output is never consumed by a further
generative stage, so -- unlike Agent 1 and Agent 2 -- it does not need to
bake a continuation cue into anything and does not need to tokenize its own
output for a downstream consumer. It still writes an OKF file, though, so
the final report carries the same auditable provenance trail (source_agent,
stage, source_block_id) as every earlier artifact in the pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path

# REPO_ROOT is computed from this file's own location (two directories up:
# src/agent_3_latency_report.py -> src/ -> repo root) rather than assumed to
# be the current working directory, because run_pipeline.py invokes this
# script as a subprocess via an absolute path and must not depend on the
# caller's cwd; inserting REPO_ROOT into sys.path lets `from utils import
# ...` resolve whether this file is run directly or via the orchestrator,
# without requiring package-relative `-m` invocation.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils import env_checks, model_loader, okf_parser, token_manager

# The 1.5B "Edge Analyst" checkpoint -- index [2] is Agent 3's position in
# the pipeline's locked-in model triplet; deliberately the smallest model,
# per data/raw_input.txt's own Edge Deployment section, so it is the one
# candidate realistically small enough for far-edge co-location.
MODEL_ID: str = env_checks.PIPELINE_MODEL_IDS[2]

# Needed for the cross-model tokenizer-equivalence check: Agent 3 is about
# to trust token arrays produced by Agent 2's 3B tokenizer, so that
# tokenizer -- not Agent 1's 7B one -- is the correct upstream reference
# point here.
UPSTREAM_MODEL_ID: str = env_checks.PIPELINE_MODEL_IDS[1]

OKF_WORKSPACE_DIR: Path = REPO_ROOT / "okf_workspace"

# Enough budget for a substantive report, not just a benchmark-sized
# snippet (matches the Protocol Engineer agent's own generation budget);
# kept as a separate constant rather than imported from that agent's module
# so each agent's generation budget can be tuned independently later
# without accidentally affecting the other agent.
AGENT_GENERATION_MAX_NEW_TOKENS: int = 220


def find_blocks_from_protocol_engineer() -> list[tuple[Path, dict]]:
    """Scan okf_workspace/ for every stage-2 evaluation Agent 2 produced.

    Unlike Agent 2's own find_blocks_for_protocol_engineer, no tag filter is
    applied here -- every stage-2 artifact the Protocol Engineer agent
    produced is treated as in-scope for a final report, with no further
    tag-based narrowing.
    """
    if not OKF_WORKSPACE_DIR.is_dir():
        raise FileNotFoundError(
            f"{OKF_WORKSPACE_DIR} does not exist -- run "
            "src/agent_1_architect.py and src/agent_2_protocol_eval.py "
            "before this script."
        )

    matched_blocks: list[tuple[Path, dict]] = []
    for okf_file_path in sorted(OKF_WORKSPACE_DIR.glob("*.md")):
        frontmatter, _body = okf_parser.read_okf(okf_file_path)

        # Filtering on `source_agent` (rather than `stage == 2` alone) means
        # this check keeps working correctly even if a future pipeline
        # variant ever renumbers stages -- the agent identity is the more
        # fundamental invariant of the two.
        if frontmatter.get("source_agent") == "agent_2_protocol_eval":
            matched_blocks.append((okf_file_path, frontmatter))

    matched_blocks.sort(key=lambda pair: pair[1]["block_id"])
    return matched_blocks


def main() -> None:
    # Same two-part precondition pattern as Agent 2: a cheap shm/GPU check,
    # plus the cross-model tokenizer-equivalence check specific to the
    # (upstream, self) pair this agent actually depends on -- Agent 3 does
    # not need to re-verify Agent 1's 7B tokenizer against its own 1.5B
    # tokenizer, since Agent 3 never touches an array Agent 1 produced
    # directly (only arrays Agent 2 re-tokenized from its own output).
    env_checks.verify_shm_and_gpu()
    env_checks.verify_tokenizer_equivalence((UPSTREAM_MODEL_ID, MODEL_ID))

    matched_blocks = find_blocks_from_protocol_engineer()
    print(
        f"[agent_3_latency_report] found {len(matched_blocks)} evaluation(s) "
        "from the Protocol Engineer agent"
    )

    # Guard clause: mirrors Agent 2's identical check -- no point loading a
    # model to produce zero reports, and a loud failure here points directly
    # at "Agent 2 hasn't run yet" rather than a silent empty pipeline output.
    if not matched_blocks:
        raise RuntimeError(
            "No stage-2 evaluation files from agent_2_protocol_eval were "
            "found -- nothing for the Edge Analyst agent to report on."
        )

    print(f"[agent_3_latency_report] loading model {MODEL_ID} ...")
    model, tokenizer = model_loader.load(MODEL_ID)

    for okf_file_path, frontmatter in matched_blocks:
        source_block_id = frontmatter["block_id"]

        # Task 4.2 in its entirety: load Agent 2's already-tokenized array
        # and feed it straight to generate() -- again, no tokenizer call on
        # the input side anywhere in this loop body.
        input_token_ids = token_manager.load_token_array(frontmatter["token_pointer"])

        generated_text, time_to_first_token_seconds, total_generation_seconds = (
            model_loader.generate_from_token_ids(
                model,
                tokenizer,
                input_token_ids,
                max_new_tokens=AGENT_GENERATION_MAX_NEW_TOKENS,
            )
        )
        print(
            f"[agent_3_latency_report] reported on {source_block_id} "
            f"(ttft={time_to_first_token_seconds * 1000:.1f} ms, "
            f"total={total_generation_seconds:.2f} s)"
        )

        # No further tokenization/serialization step here: Agent 3 is the
        # last stage, so its generated text is the pipeline's final
        # human-readable deliverable, not an intermediate artifact another
        # agent needs to load token IDs from.
        output_block_id = f"{source_block_id}_edge_report"
        frontmatter_for_final_report = {
            "block_id": output_block_id,
            "source_agent": "agent_3_latency_report",
            "stage": 3,
            "title": f"Edge Deployment Report: {frontmatter['title']}",
            "tags": ["final_report"],
            # No new token array is produced for this terminal stage, but
            # okf_parser.REQUIRED_FRONTMATTER_KEYS still mandates a
            # `token_pointer` field for schema consistency across every OKF
            # file in the pipeline -- pointing it back at the *input* array
            # this report was generated from keeps that field meaningful
            # (traceable to real bytes on disk/shm) rather than a dangling
            # placeholder path that would fail token_manager.load_token_array
            # if anything ever tried to follow it.
            "token_pointer": frontmatter["token_pointer"],
            "token_count": int(input_token_ids.shape[0]),
            # Carried over from the upstream frontmatter (Agent 2's 3B
            # tokenizer_model_id), NOT set to this agent's own MODEL_ID:
            # `token_pointer` above still points at the array Agent 2's
            # tokenizer produced (no new array is created for this terminal
            # stage), so this field must keep describing whichever tokenizer
            # actually produced the bytes at that path, not whichever model
            # most recently *read* them.
            "tokenizer_model_id": frontmatter["tokenizer_model_id"],
            "created_at": okf_parser.utc_now_iso8601(),
            "source_block_id": source_block_id,
        }
        okf_parser.write_okf(
            OKF_WORKSPACE_DIR / f"{output_block_id}.md",
            frontmatter_for_final_report,
            generated_text,
        )
        print(f"[agent_3_latency_report] wrote {output_block_id}.md")

    print(
        f"[agent_3_latency_report] done: {len(matched_blocks)} final "
        "report(s) written"
    )


if __name__ == "__main__":
    main()
