"""utils/pipeline_config.py

Centralizes small pipeline-wide constants that would otherwise need to be
duplicated across two or more independent agent scripts, where duplication
risks two copies silently drifting out of sync over time -- specifically,
the tag Agent 2 filters on must be the exact same tag Agent 1 uses to decide
which blocks to bake a continuation cue into, and a future edit to one of
those two agent scripts should not be able to break that agreement silently.
"""

from __future__ import annotations

# The exact tag set the Protocol Engineer agent scans okf_workspace/ for:
# any stage-1 block carrying at least one of these tags is considered
# in-scope for that agent's evaluation. frozenset (not a plain set or list)
# is used because this constant is shared, read-only, module-level state --
# a frozenset statically documents "this will never be mutated in place" to
# every importer, unlike a mutable set that any importer could accidentally
# `.add()` to and corrupt for every other importer sharing the same object.
PROTOCOL_ENGINEER_TARGET_TAGS: frozenset[str] = frozenset({"routing", "signaling"})
