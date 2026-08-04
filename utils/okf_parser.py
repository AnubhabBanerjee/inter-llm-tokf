"""OKF (Open Knowledge Format) file schema: read/write implementation.

Defines and implements this project's on-disk contract for handing a unit of
work from one agent to the next in the chain. The format reuses the skeleton
of Google Cloud's Open Knowledge Format spec -- a directory of UTF-8
Markdown files where each file carries a YAML frontmatter block plus a
human-readable Markdown body -- but IS NOT a strict Google-OKF v0.2
producer. See the "OKF file format" section of README.md for a full write-up
of exactly how this repo's required frontmatter fields diverge from
Google's; the short version is that Google's spec requires only `type` and
leaves everything else optional, while this repo instead requires the
routing/provenance fields listed in REQUIRED_FRONTMATTER_KEYS below (most
importantly `token_pointer`, the field that lets a downstream agent find
the pre-tokenized array a previous agent already computed instead of
re-running its own tokenizer on `body`). Conforming in spirit, not in
strict conformance -- this file is where that trade lives.

External references:
  - Google Cloud blog: How the Open Knowledge Format can improve data
    sharing (https://cloud.google.com/blog/products/data-analytics/how-the-open-knowledge-format-can-improve-data-sharing)
  - OKF v0.2 spec: https://github.com/GoogleCloudPlatform/knowledge-catalog/blob/main/okf/SPEC.md
"""

from __future__ import annotations

# datetime.now(timezone.utc) stamps every OKF file's `created_at` field with a
# timezone-aware timestamp -- naive local timestamps would make it ambiguous,
# when debugging a multi-agent run's timing later, which agent's clock (and
# which timezone) a given `created_at` was actually measured against.
from datetime import datetime, timezone

# pathlib.Path is used for every filesystem argument/return value in this
# module for the same reason as in utils/token_manager.py: OS-correct joins
# and a type callers can pass straight back into open()/exists() without
# re-wrapping a raw string themselves.
from pathlib import Path

# typing.Any is used narrowly for the frontmatter dict's value type, since
# YAML frontmatter fields legitimately mix strings (`title`), ints
# (`token_count`), and lists (`tags`) -- a single concrete type would be
# actively wrong here, not just imprecise.
from typing import Any

# PyYAML's safe_load/safe_dump (not the plain load/dump) are used exclusively:
# safe_load refuses to construct arbitrary Python objects from the YAML
# stream (only the plain scalar/list/dict types), which matters because OKF
# files are written by one agent and read by a *different* agent's process --
# treating that boundary as untrusted input, even though today all agents are
# part of the same trusted pipeline, costs nothing and avoids a foot-gun if
# this format is ever fed external data later.
import yaml

# The exact three-dash line PyYAML/Jekyll-style frontmatter tooling expects to
# delimit the YAML block from the Markdown body. Defined once as a constant
# (rather than the literal string "---" repeated at each of the 3 call sites
# below) so a future format change only needs to happen in one place.
FRONTMATTER_DELIMITER: str = "---"

# The complete set of keys every OKF file's frontmatter must carry. Enforced
# by write_okf() (guarding against a future agent silently forgetting a
# field, which would only surface much later as a confusing KeyError deep
# inside a downstream agent) rather than left as an unenforced convention.
REQUIRED_FRONTMATTER_KEYS: frozenset[str] = frozenset(
    {
        # Stable identifier for this block across the pipeline (e.g.
        # "block_003"); also used to derive the block's token array filename.
        "block_id",
        # Which agent script produced this file, e.g. "agent_1_architect" --
        # lets a human (or scripts/benchmark.py) trace provenance without
        # having to open every upstream OKF file to reconstruct the chain.
        "source_agent",
        # Pipeline stage number (1, 2, or 3) -- a cheap, redundant-with-
        # source_agent sanity field that lets run_pipeline.py assert agents
        # ran in the correct order without string-matching source_agent.
        "stage",
        # Human-readable section/block title, taken from the '##' Markdown
        # heading Agent 1 split the raw input on.
        "title",
        # List of free-text category tags (e.g. ["routing", "signaling"]) --
        # this is the exact field the Protocol Engineer agent filters on to
        # decide which upstream blocks are relevant to its evaluation.
        "tags",
        # Absolute path (as a string) to this block's `.npy` token array in
        # /dev/shm -- the load-bearing field of the entire optimization
        # strategy; every other field exists to support routing decisions
        # *around* this one.
        "token_pointer",
        # Number of tokens in the array at token_pointer, cached here so a
        # downstream agent (or the benchmark script) can log/reason about
        # array size without opening the .npy file just to check len().
        "token_count",
        # Exact Hugging Face model id whose tokenizer produced token_pointer
        # (e.g. "Qwen/Qwen2.5-Coder-7B-Instruct") -- recorded so the
        # cross-model tokenizer-equivalence guarantee can be cross-checked
        # per-file in a future audit, instead of only being trusted as a
        # one-time pipeline-start assertion.
        "tokenizer_model_id",
        # ISO-8601 UTC creation timestamp, for ordering/debugging multi-run
        # okf_workspace/ directories.
        "created_at",
    }
)


def utc_now_iso8601() -> str:
    """Return the current UTC time as an ISO-8601 string for `created_at`.

    Factored into its own function (rather than inlined at each of the 3
    agent call sites) so all OKF files in a single pipeline run use the exact
    same timestamp-formatting convention, and so a future change to that
    convention (e.g. adding microsecond precision) only touches one line.
    """
    # timezone.utc is passed explicitly rather than relying on datetime.now()'s
    # local-time default: a batch pipeline's host machine local timezone is
    # not guaranteed (or even meaningful) to stay constant across runs,
    # whereas UTC timestamps are unambiguous no matter which machine this
    # pipeline runs on next.
    return datetime.now(timezone.utc).isoformat()


def write_okf(path: Path, frontmatter: dict[str, Any], body: str) -> None:
    """Write one OKF Markdown file: a YAML frontmatter block plus a body.

    Args:
        path: destination `.md` file path (typically under okf_workspace/).
        frontmatter: metadata dict; must contain every key in
            REQUIRED_FRONTMATTER_KEYS (see that constant's docstring for the
            meaning of each field).
        body: the human-readable Markdown text content for this block.
    """
    # Guard clause: computing `missing_keys` and checking it up front (before
    # any file I/O happens) means a caller that forgot a field gets an
    # immediate, in-process Python exception naming exactly which key is
    # absent, instead of a downstream agent's read_okf() call failing later
    # with a confusing KeyError against a file that already looks "written".
    missing_keys = REQUIRED_FRONTMATTER_KEYS - frontmatter.keys()
    if missing_keys:
        raise ValueError(
            f"write_okf({path}) is missing required frontmatter keys: "
            f"{sorted(missing_keys)}"
        )

    # parents=True/exist_ok=True mirrors token_manager._ensure_shm_namespace_dir_exists:
    # okf_workspace/ is expected to already exist (it is created by the
    # scaffold), but agents that write into a fresh subdirectory (none do
    # today, but a future stage-specific subfolder is plausible) shouldn't
    # need to remember a separate mkdir step.
    path.parent.mkdir(parents=True, exist_ok=True)

    # default_flow_style=False forces YAML's block style (one key per line)
    # rather than compact `{a: 1, b: 2}` inline style -- block style is what
    # makes a human `git diff` or manual file inspection of okf_workspace/
    # actually readable, which matters since these files are the primary
    # debugging surface when Metric 2 (garbage output) needs investigating.
    # sort_keys=False preserves REQUIRED_FRONTMATTER_KEYS's declared order
    # (block_id, source_agent, stage, ... ) rather than alphabetizing, so the
    # most identity-relevant fields (block_id, source_agent) stay at the top
    # of every file regardless of Python dict insertion order at the call site.
    frontmatter_yaml_text = yaml.safe_dump(
        frontmatter, default_flow_style=False, sort_keys=False
    )

    # The full file is assembled as one string and written with a single
    # `.write_text()` call rather than multiple `.write()` calls, so a
    # concurrent reader (e.g. Agent 2 scanning okf_workspace/ while Agent 1 is
    # mid-write, in some future parallelized version of this pipeline) can
    # never observe a half-written frontmatter-without-body file.
    full_file_text = (
        f"{FRONTMATTER_DELIMITER}\n"
        f"{frontmatter_yaml_text}"
        f"{FRONTMATTER_DELIMITER}\n\n"
        f"{body}\n"
    )
    path.write_text(full_file_text, encoding="utf-8")


def read_okf(path: Path) -> tuple[dict[str, Any], str]:
    """Read one OKF Markdown file, returning (frontmatter, body).

    Args:
        path: source `.md` file path.

    Returns:
        A tuple of (frontmatter dict, body string). The frontmatter dict is
        guaranteed to contain every key in REQUIRED_FRONTMATTER_KEYS, or this
        function raises rather than returning a partially-valid dict a caller
        might not think to validate itself.
    """
    # Guard clause: an explicit FileNotFoundError with the OKF-specific
    # context (as opposed to letting Path.read_text raise its own generic
    # OSError) tells whoever is debugging a broken pipeline run immediately
    # that the problem is a missing hand-off file, not a missing token array
    # (that distinct failure mode is guarded separately in
    # token_manager.load_token_array).
    if not path.is_file():
        raise FileNotFoundError(f"OKF file not found: {path}")

    raw_text = path.read_text(encoding="utf-8")

    # split(delimiter, 2) caps the split at 2 occurrences so a `---` that
    # legitimately appears inside the Markdown body (e.g. as a horizontal
    # rule the LLM generated) does not get mistaken for a third frontmatter
    # boundary -- only the first two `---` lines in the file are ever treated
    # as frontmatter delimiters, regardless of how many more appear later.
    parts = raw_text.split(f"{FRONTMATTER_DELIMITER}\n", 2)

    # Guard clause: a well-formed OKF file always splits into exactly 3 parts
    # ["", frontmatter_yaml, body] because the file starts with the
    # delimiter; anything else means this file was hand-edited or corrupted
    # and does not actually follow the OKF convention this parser implements.
    if len(parts) != 3:
        raise ValueError(
            f"{path} does not look like a valid OKF file (expected a leading "
            f"'{FRONTMATTER_DELIMITER}'-delimited YAML block, found "
            f"{len(parts) - 1} delimiter-separated section(s))."
        )

    _leading_empty_str, frontmatter_yaml_text, body = parts

    # yaml.safe_load (see the module-level import comment) parses the middle
    # section back into a plain dict -- `or {}` guards the edge case of a
    # syntactically-empty-but-present frontmatter block parsing to `None`
    # rather than a dict, which would otherwise make the missing-keys check
    # below raise a confusing AttributeError instead of the intended
    # ValueError naming every required key as missing.
    frontmatter = yaml.safe_load(frontmatter_yaml_text) or {}

    # Re-validate on read, not just on write: a file could have been produced
    # by a future/older version of write_okf(), hand-edited during debugging,
    # or copied in from elsewhere -- read_okf() is the one place every
    # downstream agent enters this data, so it is the right place to
    # guarantee the same invariant write_okf() promises, rather than trusting
    # that whatever wrote this file necessarily used this same module.
    missing_keys = REQUIRED_FRONTMATTER_KEYS - frontmatter.keys()
    if missing_keys:
        raise ValueError(
            f"{path} frontmatter is missing required keys: {sorted(missing_keys)}"
        )

    # `.strip("\n")` trims only the leading/trailing blank line(s) the
    # `f"...{delimiter}\n\n{body}\n"` assembly in write_okf() introduces,
    # without touching intentional blank lines *inside* the body content
    # (a plain `.strip()` would be too aggressive if the LLM-generated body
    # ever legitimately starts/ends with meaningful whitespace-adjacent
    # Markdown syntax like a list).
    return frontmatter, body.strip("\n")
