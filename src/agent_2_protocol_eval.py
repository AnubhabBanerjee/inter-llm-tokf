"""Agent 2 -- "The Protocol Engineer" (Qwen2.5-Coder-3B-Instruct).

The second stage of the pipeline, responsible for:
  1. Scanning okf_workspace/ for OKF files tagged with routing/signaling
     constraints and extracting each one's `token_pointer`.
  2. Direct Token Ingestion -- loading the `.npy` array and feeding it
     straight to `model.generate(input_ids=...)`, never calling this
     agent's own tokenizer on the *input* side.
  3. Generating a technical evaluation, tokenizing *that* output (this side
     of the tokenizer genuinely cannot be bypassed -- newly generated text
     has, by definition, never been tokenized by anyone yet), and saving a
     new OKF file for Agent 3.

Design note on "one file" vs "many files": this implementation treats each
tagged Agent-1 block as an independent unit of work end to end -- producing
one evaluation OKF file per matched input block -- rather than concatenating
multiple already-tokenized blocks (each of which has its own baked-in
continuation cue, see agent_1_architect.py) into a single input, which would
require re-tokenizing to fix up mid-sequence cue placement and would itself
violate the "entirely bypassing the tokenizer" constraint on this agent's
input side.
"""

from __future__ import annotations

import sys
from pathlib import Path

# REPO_ROOT is computed from this file's own location (two directories up:
# src/agent_2_protocol_eval.py -> src/ -> repo root) rather than assumed to
# be the current working directory, because run_pipeline.py invokes this
# script as a subprocess via an absolute path and must not depend on the
# caller's cwd; inserting REPO_ROOT into sys.path lets `from utils import
# ...` resolve whether this file is run directly or via the orchestrator,
# without requiring package-relative `-m` invocation.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils import env_checks, model_loader, okf_parser, pipeline_config, token_manager

# The 3B "Protocol Engineer" checkpoint -- index [1] is Agent 2's position in
# the pipeline's locked-in model triplet.
MODEL_ID: str = env_checks.PIPELINE_MODEL_IDS[1]

# Agent 1's model id is needed here (not just Agent 2's own) specifically to
# run the cross-model tokenizer-equivalence check below: the whole point of
# that check is confirming Agent 1's tokenizer and *this* agent's tokenizer
# agree, before this agent trusts a token array Agent 1 produced.
UPSTREAM_MODEL_ID: str = env_checks.PIPELINE_MODEL_IDS[0]

OKF_WORKSPACE_DIR: Path = REPO_ROOT / "okf_workspace"

# A larger generation budget than utils.model_loader.DEFAULT_MAX_NEW_TOKENS
# (64, tuned for the benchmark script's TTFT comparison, where the *first*
# token's latency matters far more than the total length) -- a real protocol
# evaluation needs enough tokens to actually say something substantive about
# the three routing/signaling concerns raised in data/raw_input.txt.
AGENT_GENERATION_MAX_NEW_TOKENS: int = 220

# Appended (via this agent's own tokenizer, since it is tokenizing brand-new
# text nobody has ever tokenized before -- see this module's docstring) to
# the generated evaluation text before it is serialized for Agent 3, for the
# same reason the Architect agent bakes in a continuation cue of its own:
# Agent 3 must receive a token array that already represents its complete
# prompt, since it too performs Direct Token Ingestion and must not need to
# run its own tokenizer on an instruction string.
EDGE_ANALYST_CONTINUATION_CUE: str = (
    "\n\n---\n"
    "Task for the Edge Analyst agent: using the protocol evaluation above, "
    "write the final edge latency and deployment optimization report.\n\n"
    "Edge Latency and Deployment Report:\n"
)


def find_blocks_for_protocol_engineer() -> list[tuple[Path, dict]]:
    """Scan okf_workspace/ for stage-1 blocks tagged routing/signaling.

    Returns a list of (okf_file_path, frontmatter) pairs, sorted by
    `block_id` so this agent's processing order (and hence the numeric
    suffixes on its own output files) is deterministic across runs, which
    matters for reproducible benchmarking in scripts/benchmark.py.
    """
    # Guard clause: an empty/missing okf_workspace/ means Agent 1 has not
    # run yet (or was pointed at a different directory) -- surfacing that
    # immediately, by name, is far clearer than this agent silently finding
    # zero matching blocks and printing a confusing "0 blocks processed"
    # summary that looks like a tagging bug rather than a missing prior stage.
    if not OKF_WORKSPACE_DIR.is_dir():
        raise FileNotFoundError(
            f"{OKF_WORKSPACE_DIR} does not exist -- run "
            "src/agent_1_architect.py before this script."
        )

    matched_blocks: list[tuple[Path, dict]] = []
    for okf_file_path in sorted(OKF_WORKSPACE_DIR.glob("*.md")):
        frontmatter, _body = okf_parser.read_okf(okf_file_path)

        # `source_agent` (not just `stage == 1`) is checked so a re-run of
        # this exact script -- which itself writes stage=2 files into the
        # same okf_workspace/ directory -- can never accidentally re-select
        # its own prior output as if it were fresh Agent-1 input.
        is_stage_one_block = frontmatter.get("source_agent") == "agent_1_architect"

        # Set intersection (not `in`) against PROTOCOL_ENGINEER_TARGET_TAGS
        # correctly handles a block carrying multiple tags (e.g.
        # ["routing", "signaling", "deployment"]) -- only *one* of the
        # target tags needs to be present, not an exact tag-set match.
        has_target_tag = bool(
            set(frontmatter.get("tags", []))
            & pipeline_config.PROTOCOL_ENGINEER_TARGET_TAGS
        )

        if is_stage_one_block and has_target_tag:
            matched_blocks.append((okf_file_path, frontmatter))

    # Sorting by block_id (a zero-padded "block_NNN_..." string) rather than
    # by filesystem glob order alone makes the sort order robust even if a
    # future OS/filesystem ever returns glob() results in a different order
    # than lexical path order.
    matched_blocks.sort(key=lambda pair: pair[1]["block_id"])
    return matched_blocks


def main() -> None:
    # Both prechecks run before any model download/load: shm capacity (this
    # agent writes one new token array per matched block, still KB-scale)
    # and, critically, tokenizer equivalence between the model that produced
    # the arrays this agent is about to trust (Agent 1's 7B) and this
    # agent's own model (3B) -- this is the runtime guarantee that makes
    # entirely bypassing the string prompt/tokenizer on the way in safe
    # rather than a silent correctness gamble.
    env_checks.verify_shm_and_gpu()
    env_checks.verify_tokenizer_equivalence((UPSTREAM_MODEL_ID, MODEL_ID))

    matched_blocks = find_blocks_for_protocol_engineer()
    print(
        f"[agent_2_protocol_eval] found {len(matched_blocks)} block(s) "
        "tagged routing/signaling"
    )

    # Guard clause: proceeding to load a multi-GB model just to process zero
    # blocks would waste minutes of download/load time for no output --
    # failing loudly here also surfaces a mis-tagged raw_input.txt (or an
    # overly narrow TAG_KEYWORD_PATTERNS set in Agent 1) as an immediate,
    # actionable error instead of a silent no-op.
    if not matched_blocks:
        raise RuntimeError(
            "No stage-1 blocks tagged with "
            f"{sorted(pipeline_config.PROTOCOL_ENGINEER_TARGET_TAGS)} were "
            "found -- nothing for the Protocol Engineer agent to evaluate."
        )

    print(f"[agent_2_protocol_eval] loading model {MODEL_ID} ...")
    model, tokenizer = model_loader.load(MODEL_ID)

    for okf_file_path, frontmatter in matched_blocks:
        source_block_id = frontmatter["block_id"]

        # Direct Token Ingestion, in its entirety: load the array Agent 1
        # already computed, feed it straight into generate() -- no
        # `tokenizer(...)`/`tokenizer.encode(...)` call happens on this
        # input anywhere in this loop body.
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
            f"[agent_2_protocol_eval] evaluated {source_block_id} "
            f"(ttft={time_to_first_token_seconds * 1000:.1f} ms, "
            f"total={total_generation_seconds:.2f} s)"
        )

        # This tokenizer call is unavoidable: this text was generated one
        # line above and has never existed as tokens before, so there is no
        # prior array to reuse here -- this is the one CPU-tokenizer cost
        # this agent legitimately pays, in exchange for saving Agent 3 from
        # having to pay an equivalent cost on the *input* side.
        output_block_id = f"{source_block_id}_protocol_eval"
        text_to_tokenize_for_next_agent = generated_text + EDGE_ANALYST_CONTINUATION_CUE
        output_token_ids = tokenizer(
            text_to_tokenize_for_next_agent, return_tensors="pt"
        ).input_ids[0]
        output_token_pointer_path = token_manager.save_token_array(
            output_token_ids, output_block_id
        )

        frontmatter_for_next_agent = {
            "block_id": output_block_id,
            "source_agent": "agent_2_protocol_eval",
            "stage": 2,
            "title": f"Protocol Evaluation: {frontmatter['title']}",
            "tags": ["protocol_evaluation"],
            "token_pointer": str(output_token_pointer_path),
            "token_count": int(output_token_ids.shape[0]),
            "tokenizer_model_id": MODEL_ID,
            "created_at": okf_parser.utc_now_iso8601(),
            # Not in okf_parser.REQUIRED_FRONTMATTER_KEYS -- an additive,
            # optional field write_okf() happily preserves -- kept here so a
            # human (or scripts/benchmark.py) can trace this evaluation back
            # to the exact Agent-1 block it was produced from without having
            # to string-parse `block_id`.
            "source_block_id": source_block_id,
        }
        okf_parser.write_okf(
            OKF_WORKSPACE_DIR / f"{output_block_id}.md",
            frontmatter_for_next_agent,
            generated_text,
        )
        print(f"[agent_2_protocol_eval] wrote {output_block_id}.md")

    print(
        f"[agent_2_protocol_eval] done: {len(matched_blocks)} evaluation(s) "
        "written for the Edge Analyst agent"
    )


if __name__ == "__main__":
    main()
