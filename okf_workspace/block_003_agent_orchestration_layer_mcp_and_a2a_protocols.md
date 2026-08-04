---
block_id: block_003_agent_orchestration_layer_mcp_and_a2a_protocols
source_agent: agent_1_architect
stage: 1
title: 'Agent Orchestration Layer: MCP and A2A Protocols'
tags:
- routing
- signaling
- deployment
token_pointer: /dev/shm/qwen_tokens/block_003_agent_orchestration_layer_mcp_and_a2a_protocols.npy
token_count: 2292
tokenizer_model_id: Qwen/Qwen2.5-Coder-7B-Instruct
created_at: '2026-08-04T12:41:39.237586+00:00'
---

The orchestration layer connecting the three agents borrows two protocol concepts from the broader agentic-AI ecosystem: MCP (Model Context Protocol), used here to standardize how each agent receives structured context about the network state it is reasoning over, and A2A (Agent-to-Agent protocol), used to standardize how one agent hands off a completed unit of work to the next agent in the chain, effectively defining the routing path a unit of work takes through the pipeline. In this design, A2A hand-offs are not implemented as live RPC calls between resident agent processes; instead, each agent runs to completion, writes its output as a self-contained artifact, and exits. The next agent in the chain discovers that artifact, reads it, and proceeds. This "write, exit, discover" pattern -- and the routing and signaling assumptions it makes about how artifacts are discovered -- is what allows the three agents to run sequentially on a single GPU without ever needing to hold more than one model's weights in device memory at a time.

### MCP Context Object Field Considerations

The MCP context object is the structured container each agent receives describing the piece of network state (or, in this pipeline's concrete instantiation, the piece of design-document text) it is being asked to reason about. The following considerations were raised during architecture review and are recorded here for the Protocol Engineer agent to evaluate against the current field schema.

C-1. Every MCP context object must carry a stable identifier that survives serialization to and from shared memory, so a routing decision can always be traced back to the exact context that produced it.
C-2. The context object's provenance chain must record which agent produced it and at which pipeline stage, mirroring the block_id/source_agent/stage fields already present in this pipeline's OKF metadata schema.
C-3. Context objects must never embed raw credentials or session tokens belonging to a live network function, even for illustrative or test purposes, since a context object may be logged for audit.
C-4. A context object's routing metadata (which downstream agent should consume it) must be derivable from tags attached at creation time, not inferred later from the object's content, to keep the routing decision auditable.
C-5. Context objects that reference routing or signaling constraints specifically must be distinguishable, at the schema level, from context objects carrying only general architectural narrative, so a downstream Protocol Engineer agent can filter cheaply.
C-6. The size of a context object's payload should be bounded, since an unbounded MCP context object risks exceeding a downstream agent's effective context window before any agent-specific instruction is even appended.
C-7. Context objects must specify which tokenizer produced any pre-tokenized payload they carry, since this pipeline's entire optimization strategy depends on that field being both present and independently verifiable.
C-8. A context object that fails schema validation on read should cause the consuming agent to fail loudly rather than silently proceed with partial or default field values.
C-9. Context object timestamps should be recorded in a single canonical timezone across every agent, to keep multi-run debugging tractable when comparing artifacts produced hours apart.
C-10. Context objects produced by a crashed agent mid-write should never be mistaken for a complete, valid hand-off by the next agent in the chain.
C-11. The relationship between one context object and the object it was derived from (its "source block") should be explicit and queryable, not reconstructable only by string-matching filenames.
C-12. Context objects intended purely for human review, versus those intended for direct machine consumption by the next agent, should be visually and structurally distinguishable in the workspace directory.
C-13. A context object's tag vocabulary should be a closed, documented set rather than an open-ended free-text field, so that filtering logic in a downstream agent cannot silently miss a semantically-equivalent but differently-spelled tag.
C-14. Context objects should degrade gracefully if an optional field is missing, but must fail hard if a load-bearing field -- such as the pointer to a pre-tokenized payload -- is missing.
C-15. The MCP context schema should be versioned explicitly, so a future schema change does not silently break an agent that was written against an earlier version of the schema.

### A2A Hand-off Semantics Considerations

The A2A protocol's hand-off semantics govern exactly how one agent's completed work becomes the next agent's input. The following considerations were raised specifically about the "write, exit, discover" pattern used in this pipeline.

H-1. A hand-off artifact must be written completely, in one atomic operation from the perspective of any reader, so a downstream agent scanning the workspace directory can never observe a half-written file.
H-2. The discovery mechanism a downstream agent uses to find upstream hand-offs must be deterministic across runs, so re-running the same pipeline against the same input produces the same processing order every time.
H-3. A hand-off artifact's tags are the only mechanism a downstream agent should use to decide relevance; content-sniffing the artifact's body to guess relevance is explicitly discouraged, since it reintroduces the CPU cost this whole design exists to avoid.
H-4. Hand-off artifacts should never be mutated in place after being written; if a correction is needed, a new artifact with a new identifier should be written instead, preserving the original for audit.
H-5. A downstream agent must never assume it is the only consumer of a given hand-off artifact; the same artifact could, in principle, be relevant to more than one downstream agent's filter.
H-6. The hand-off mechanism must remain functionally correct even if the upstream and downstream agents are versions of the pipeline built weeks apart, provided the underlying OKF schema version is compatible.
H-7. A hand-off artifact's absence should be distinguishable, in the downstream agent's error reporting, from a hand-off artifact that exists but fails validation -- these are different failure modes with different remediation paths.
H-8. The A2A hand-off should carry enough provenance that an operator auditing a final report can walk the entire chain backward to the original raw input text without consulting any external log.
H-9. Hand-off artifacts should be cleaned up according to an explicit, documented retention policy, rather than accumulating indefinitely in the workspace directory across repeated pipeline runs.
H-10. The hand-off protocol must not assume the downstream agent starts immediately after the upstream agent finishes; an arbitrary delay between hand-off and pickup must not corrupt or expire the artifact.
H-11. A2A hand-offs in this design intentionally avoid live RPC specifically so that no agent's failure can block another agent that has already received its hand-off and is proceeding independently.
H-12. The hand-off artifact format should be human-readable without any special tooling, so an operator can inspect a stuck pipeline's state with a plain text editor during an incident.
H-13. Every hand-off should be idempotent to re-processing: running the downstream agent twice against the same upstream artifact should not silently double-count or duplicate work.
H-14. The hand-off mechanism's dependency on shared memory rather than persistent disk must be documented clearly enough that an operator understands hand-off artifacts do not survive a host reboot.
H-15. A hand-off artifact's declared tokenizer identity must be independently verifiable by the downstream agent before that agent trusts any pre-tokenized payload the artifact references.

### Deployment Topology Considerations for the Orchestration Layer

Because the three agents never run concurrently within this pipeline, the deployment topology question is less about load-balancing across replicas and more about sequencing, isolation, and resource hand-back between one agent's process lifetime and the next.

D-1. Each agent must run as its own operating-system process, not as an in-process function call within a shared Python interpreter, so that the CUDA context and every megabyte of VRAM it holds is released deterministically when that process exits.
D-2. The orchestrator responsible for sequencing the three agent processes must treat a non-zero exit code from any agent as a hard failure, halting the pipeline rather than attempting to proceed with a partial hand-off chain.
D-3. Shared-memory cleanup must happen in a `finally`-equivalent block at the orchestrator level, so a mid-pipeline crash never leaves stale token arrays occupying tmpfs capacity indefinitely.
D-4. The orchestrator must verify, before launching any agent process, that the tmpfs-backed shared-memory region has enough free capacity for the largest token array the upcoming stage is expected to produce.
D-5. Agent process launch order must be fixed and documented, since the entire hand-off chain depends on each agent finding its upstream artifacts already written when it starts scanning the workspace directory.
D-6. The orchestrator should log wall-clock duration per agent stage separately, since a regression in one agent's latency should not be masked by averaging it against the other two stages' durations.
D-7. A deployment topology that colocates all three agents on a single GPU is the baseline assumption of this design; any topology that instead spreads agents across multiple hosts must re-derive the shared-memory hand-off mechanism entirely, since tmpfs does not span hosts.
D-8. The orchestrator must not assume any particular agent's model weights are already resident in host page cache; cold-start disk I/O time for model loading should be accounted for separately from the token-injection latency this pipeline is optimizing.
D-9. Resource limits (VRAM, tmpfs capacity, process count) should be enforced at the orchestrator level, not left to each agent to discover only after it has already failed partway through its work.
D-10. The orchestrator's precondition checks -- including the tokenizer-equivalence verification described elsewhere in this design -- must run once, before any agent process is launched, rather than being re-checked redundantly inside every agent.
D-11. A deployment topology intended for production should treat the workspace directory (where OKF hand-off artifacts are written) as ephemeral scratch space, not as a durable store of record for any decision the pipeline makes.
D-12. The orchestrator must be able to re-run a single failed stage without re-running the stages that already completed successfully, provided their hand-off artifacts are still present and valid.
D-13. Any monitoring layered on top of this deployment topology should treat "agent process running" and "agent process making progress" as distinct health signals, since a hung agent still counts as a running process.
D-14. The orchestrator's own memory footprint must remain small relative to any of the three agents' model weights, so that orchestration logic never becomes the reason a deployment fails to fit its VRAM budget.
D-15. A deployment topology that eventually moves the smallest agent to a far-edge site must still satisfy the same tokenizer-equivalence guarantee this design enforces for the single-host case, or the token-injection optimization silently stops being valid.
