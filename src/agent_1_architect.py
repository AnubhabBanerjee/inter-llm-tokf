"""Agent 1 -- "The Architect" (Qwen2.5-Coder-7B-Instruct's tokenizer).

The first stage of the pipeline, responsible for:
  1. Ingesting data/raw_input.txt and splitting it into logical blocks.
  2. Tokenizing each block and serializing the resulting integer array to
     /dev/shm/qwen_tokens/.
  3. Writing each block's text to okf_workspace/ as an OKF Markdown file,
     with a `token_pointer` field in its YAML frontmatter.

Notably absent from this list is any call to `model.generate()` -- this
agent's job is structural (split + tag + tokenize + serialize), not
generative. Consequently this script only ever loads the 7B model's
*tokenizer*, never its weights, which saves a multi-GB checkpoint
download/load for a role that never runs a forward pass.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# REPO_ROOT is computed from this file's own location (two directories up:
# src/agent_1_architect.py -> src/ -> repo root) rather than assumed to be
# the current working directory, because run_pipeline.py invokes this script
# as a subprocess via an absolute path and must not depend on the caller's
# cwd; inserting REPO_ROOT into sys.path lets `from utils import ...` resolve
# whether this file is run directly (`python src/agent_1_architect.py`) or
# via the orchestrator, without requiring package-relative `-m` invocation.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# transformers.AutoTokenizer is imported directly (bypassing
# utils.model_loader.load(), which also loads full model weights) since this
# agent, uniquely among the three, never performs generation and therefore
# has no use for the model half of that function.
from transformers import AutoTokenizer

from utils import env_checks, okf_parser, pipeline_config, token_manager

# The 7B "Architect" checkpoint -- index [0] is this agent's position in the
# pipeline's locked-in model triplet, kept as a named constant here rather
# than a bare literal so a future reader does not have to cross-reference
# env_checks.PIPELINE_MODEL_IDS to know which model this specific script
# corresponds to.
MODEL_ID: str = env_checks.PIPELINE_MODEL_IDS[0]

RAW_INPUT_PATH: Path = REPO_ROOT / "data" / "raw_input.txt"
OKF_WORKSPACE_DIR: Path = REPO_ROOT / "okf_workspace"

# Matches every level-2 Markdown heading ("## Title") at the start of a line;
# `re.MULTILINE` makes `^`/`$` match at each line boundary rather than only
# at the very start/end of the whole document, which is required since
# data/raw_input.txt contains multiple such headings. Level-2 (not level-1,
# "# Title") is used deliberately: the single "# Design Document: ..." line
# is the document's overall title, not a block boundary, so splitting on it
# too would incorrectly fold the entire document into one giant "block".
SECTION_HEADER_PATTERN = re.compile(r"^## (.+)$", re.MULTILINE)

# Each entry maps a tag name to a compiled regex that decides whether that
# tag applies to a given block's title+body text. `\b...\b` word boundaries
# (rather than a bare substring search) prevent, e.g., the tag "routing"
# from firing on an unrelated word that merely contains "rout" as a
# substring -- correctness here matters because this exact tag set is what
# Agent 2 uses to decide which blocks it is responsible for evaluating.
TAG_KEYWORD_PATTERNS: dict[str, re.Pattern[str]] = {
    "routing": re.compile(r"\brout(e|es|ed|ing)?\b", re.IGNORECASE),
    "signaling": re.compile(r"\bsignal(s|ing|ling)?\b", re.IGNORECASE),
    "security": re.compile(
        r"\b(security|compliance|encryption|authentication)\b", re.IGNORECASE
    ),
    "deployment": re.compile(
        r"\b(edge|deployment|latency|far-edge)\b", re.IGNORECASE
    ),
}

# Appended (only for blocks tagged with a PROTOCOL_ENGINEER_TARGET_TAGS tag)
# to the text that gets tokenized -- but never to the text written into the
# OKF file's human-readable Markdown body -- so that the resulting token
# array already represents a complete continuation prompt for Agent 2. This
# is required, not optional: Agent 2 feeds its input straight to the model's
# embedding layer, entirely bypassing its own tokenizer, so any instruction
# it needs must already be baked into the token array this agent produces --
# if Agent 2 tokenized an instruction string itself, the bypass would no
# longer be complete.
PROTOCOL_ENGINEER_CONTINUATION_CUE: str = (
    "\n\n---\n"
    "Task for the Protocol Engineer agent: write a concise technical "
    "evaluation of the A2A protocol flow and MCP design efficiency implied "
    "by the section above.\n\n"
    "Technical Evaluation:\n"
)


def slugify_title(title: str) -> str:
    """Turn a Markdown heading into a filesystem- and OKF-id-safe slug.

    e.g. "Routing and Signaling Integration Points" ->
    "routing_and_signaling_integration_points".
    """
    lowercased_title = title.lower()

    # Any run of characters that is not a lowercase letter or digit
    # (including spaces, punctuation like "&"/"," /":" that legitimately
    # appear in this document's headings, and consecutive dashes from an
    # already-hyphenated heading) collapses to a single underscore, so the
    # slug never contains two path-separator-adjacent characters that could
    # confuse a filesystem or a shell command downstream.
    slug_with_collapsed_separators = re.sub(r"[^a-z0-9]+", "_", lowercased_title)

    # Leading/trailing underscores (produced when the title starts or ends
    # with punctuation, e.g. a trailing colon) are stripped so block ids read
    # cleanly as "block_003_mobile_core_network_overview", never with a
    # stray leading/trailing "_003__title_".
    return slug_with_collapsed_separators.strip("_")


def split_into_blocks(raw_document_text: str) -> list[tuple[str, str]]:
    """Split raw_input.txt into (title, body) pairs at each '##' heading.

    Returns:
        A list of (title, body) tuples in document order. `body` is the
        text strictly between one heading and the next (or end of
        document), with surrounding whitespace stripped.
    """
    section_header_matches = list(SECTION_HEADER_PATTERN.finditer(raw_document_text))

    # Guard clause: a raw_input.txt with zero '##' headings would otherwise
    # silently produce zero blocks and zero OKF files -- an empty pipeline
    # run that "succeeds" without doing anything is far more dangerous to
    # debug later than a loud, immediate failure naming the exact file that
    # doesn't match the expected format.
    if not section_header_matches:
        raise ValueError(
            f"{RAW_INPUT_PATH} contains no '## ' level-2 headings to split "
            "into blocks; expected at least one Markdown section."
        )

    blocks: list[tuple[str, str]] = []
    for match_index, header_match in enumerate(section_header_matches):
        title = header_match.group(1).strip()

        # The body of this section runs from the end of this header line to
        # the start of the *next* header match, or to the end of the
        # document for the final section -- computed via a lookahead into
        # `section_header_matches[match_index + 1]` rather than a second
        # regex pass, since the match objects already carry the exact
        # character offsets needed.
        body_start_offset = header_match.end()
        is_final_section = match_index + 1 == len(section_header_matches)
        body_end_offset = (
            len(raw_document_text)
            if is_final_section
            else section_header_matches[match_index + 1].start()
        )

        body = raw_document_text[body_start_offset:body_end_offset].strip()
        blocks.append((title, body))

    return blocks


def assign_tags(title: str, body: str) -> list[str]:
    """Deterministically tag a block from its title+body text.

    A rule-based (regex keyword) tagger, not an LLM call, is used
    deliberately: tagging happens before any model is loaded in this
    script, and this stage's job is only to map the text into logical,
    labeled blocks -- not to reason about their content -- which a keyword
    scan satisfies deterministically and auditably.
    """
    combined_text = f"{title}\n{body}"

    # dict-comprehension-style filter: a tag is included iff its pattern
    # finds at least one match anywhere in the combined title+body text --
    # `.search` (not `.match`) is used because the keyword can legitimately
    # appear anywhere in the text, not only at its very start.
    matched_tags = [
        tag_name
        for tag_name, pattern in TAG_KEYWORD_PATTERNS.items()
        if pattern.search(combined_text)
    ]

    # A block that matches none of the known keyword categories still needs
    # a non-empty `tags` list (OKF's schema always includes this field, see
    # utils/okf_parser.REQUIRED_FRONTMATTER_KEYS) -- "general" documents
    # explicitly that this block was considered and found to carry none of
    # the specific concerns Agent 2 filters on, rather than silently
    # producing an empty list that could be mistaken for a tagging bug.
    return matched_tags or ["general"]


def main() -> None:
    # Agent 1 never consumes another agent's token array (it is the first
    # stage), so it only needs the lightweight shm/GPU precondition check --
    # the full cross-model tokenizer-equivalence check belongs to whichever
    # agent is about to *trust* a token array produced by a different
    # model's tokenizer, which is Agent 2, not Agent 1.
    env_checks.verify_shm_and_gpu()

    # Guard clause: fail immediately, before touching the tokenizer or the
    # network, if the one input file this entire pipeline run depends on is
    # missing -- a much clearer failure than an opaque FileNotFoundError
    # traceback from deep inside Path.read_text().
    if not RAW_INPUT_PATH.is_file():
        raise FileNotFoundError(
            f"Agent 1 expects its source document at {RAW_INPUT_PATH}, "
            "but no such file exists."
        )

    raw_document_text = RAW_INPUT_PATH.read_text(encoding="utf-8")

    # Loading only the tokenizer (never AutoModelForCausalLM) is the concrete
    # realization of this module's docstring claim: Agent 1 performs no
    # generation, so downloading/loading ~14 GB of 7B model weights here
    # would be pure waste.
    print(f"[agent_1_architect] loading tokenizer for {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    blocks = split_into_blocks(raw_document_text)
    print(f"[agent_1_architect] split {RAW_INPUT_PATH.name} into {len(blocks)} blocks")

    # A running total (rather than checking shm capacity per-block) mirrors
    # how verify_shm_and_gpu() above already validated a whole-run budget
    # up front; this counter exists purely for the human-readable summary
    # line printed at the end of main(), not as a second capacity check.
    total_tokens_serialized = 0

    for one_based_block_index, (title, body) in enumerate(blocks, start=1):
        tags = assign_tags(title, body)
        block_id = f"block_{one_based_block_index:03d}_{slugify_title(title)}"

        # Only blocks Agent 2 will actually scan for (see
        # utils.pipeline_config.PROTOCOL_ENGINEER_TARGET_TAGS) get the
        # continuation cue baked into their tokenized text -- every other
        # block is tokenized as plain body text, since no downstream agent
        # in this pipeline will ever run `.generate()` against it, and
        # baking in an unused instruction would just waste tokens/shm bytes.
        block_is_for_protocol_engineer = bool(
            set(tags) & pipeline_config.PROTOCOL_ENGINEER_TARGET_TAGS
        )
        text_to_tokenize = (
            body + PROTOCOL_ENGINEER_CONTINUATION_CUE
            if block_is_for_protocol_engineer
            else body
        )

        # `return_tensors="pt"` + `[0]` strips the implicit batch-of-1
        # dimension `tokenizer(...)` always adds, giving the exact 1-D shape
        # `token_manager.save_token_array` requires (see that function's
        # dimensionality guard clause).
        token_ids = tokenizer(text_to_tokenize, return_tensors="pt").input_ids[0]

        token_pointer_path = token_manager.save_token_array(token_ids, block_id)
        total_tokens_serialized += int(token_ids.shape[0])

        frontmatter = {
            "block_id": block_id,
            "source_agent": "agent_1_architect",
            "stage": 1,
            "title": title,
            "tags": tags,
            "token_pointer": str(token_pointer_path),
            "token_count": int(token_ids.shape[0]),
            "tokenizer_model_id": MODEL_ID,
            "created_at": okf_parser.utc_now_iso8601(),
        }

        # The OKF file's Markdown body is the original `body` text (never
        # `text_to_tokenize`), so a human reading okf_workspace/*.md sees
        # exactly the source design-doc section, not an internal
        # continuation-cue implementation detail that only matters to
        # whichever agent later loads this block's token_pointer.
        okf_parser.write_okf(OKF_WORKSPACE_DIR / f"{block_id}.md", frontmatter, body)

        tag_summary = ",".join(tags)
        print(
            f"[agent_1_architect] wrote {block_id}.md "
            f"(tags=[{tag_summary}], tokens={token_ids.shape[0]})"
        )

    print(
        f"[agent_1_architect] done: {len(blocks)} blocks, "
        f"{total_tokens_serialized} total tokens serialized to "
        f"{token_manager.QWEN_TOKENS_SHM_DIR}"
    )


if __name__ == "__main__":
    main()
