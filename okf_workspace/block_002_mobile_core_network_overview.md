---
block_id: block_002_mobile_core_network_overview
source_agent: agent_1_architect
stage: 1
title: Mobile Core Network Overview
tags:
- routing
- signaling
- deployment
token_pointer: /dev/shm/qwen_tokens/block_002_mobile_core_network_overview.npy
token_count: 1948
tokenizer_model_id: Qwen/Qwen2.5-Coder-7B-Instruct
created_at: '2026-08-04T12:41:39.228808+00:00'
---

The 5G mobile core network's control plane is composed of a set of network functions -- AMF (Access and Mobility Management Function), SMF (Session Management Function), UPF (User Plane Function), and PCF (Policy Control Function) among others -- that exchange signaling messages over the service-based interface (SBI). Historically, operators have relied on static rule engines and manually authored policy tables to decide how these functions route and prioritize traffic. As network slices multiply and edge deployments proliferate, the combinatorial space of routing and signaling decisions has outgrown what a static rule engine can reasonably encode, motivating the introduction of LLM-based reasoning agents that can be pointed at a natural-language description of a proposed configuration and asked to evaluate it before it is rolled out.

### Network Function Routing and Signaling Touchpoints

The following touchpoints enumerate, per network function, where the proposed agent orchestration layer would need to observe or influence existing routing and signaling behavior. Each touchpoint is written as a standalone item so the Protocol Engineer agent can evaluate them independently rather than needing to hold the entire network function inventory in context at once.

N-1. AMF registration routing: the AMF selects a serving AMF instance during initial registration based on Requested NSSAI and TAI; any agent-mediated advisory must not alter this selection path, only annotate it for later review.
N-2. AMF mobility signaling: N2 handover signaling between source and target AMF must complete within existing 3GPP timers regardless of whether an agent is concurrently evaluating the handover's routing metadata.
N-3. AMF-to-SMF signaling: the Nsmf_PDUSession_CreateSMContext service operation is a routing decision point the agent orchestration layer must treat as read-only telemetry, never as an interception point.
N-4. SMF session routing: SMF selects a UPF based on DNN, S-NSSAI, and UE location; the Protocol Engineer agent's evaluation role is to check that any proposed agent-visible routing metadata does not leak session-identifying information into a lower-trust log tier.
N-5. SMF PDU session signaling: N4 signaling between SMF and UPF establishes the actual forwarding rules; this is precisely the signaling class the orchestration layer's A2A hand-offs must never be mistaken for on a shared message bus.
N-6. UPF traffic routing: UPF forwarding decisions happen in the user plane and are explicitly out of scope for agent-mediated evaluation, since none of the three agents in this pipeline operate on user-plane packets.
N-7. UPF usage reporting signaling: N4 usage reports feed charging and policy decisions; if an agent orchestration layer is ever extended to reason about these, the volume of signaling traffic this generates at scale must be modeled first.
N-8. PCF policy routing: PCF's policy decisions determine QoS routing for a given session; any LLM-based advisory role here needs its recommendations logged with a routing-decision provenance trail distinct from the automated PCF decision path.
N-9. PCF-AMF signaling: the Namf_EventExposure interface is a signaling channel the agent orchestration layer could plausibly subscribe to for read-only awareness, but the design explicitly excludes this from the current phase.
N-10. NRF-mediated service discovery: every SBI producer/consumer pair discovers each other through the NRF; the orchestration layer's own agent-to-agent discovery mechanism is deliberately kept separate from NRF to avoid conflating agent hand-offs with genuine 3GPP service discovery.
N-11. Cross-slice routing isolation: network slicing requires strict routing isolation between slices; an agent evaluating one slice's configuration must never be handed token arrays derived from another slice's raw configuration text.
N-12. Roaming signaling: inter-PLMN signaling via the SEPP introduces a trust boundary the orchestration layer does not cross in this design -- all three agents run entirely within the home PLMN's compute environment.
N-13. Emergency session routing: emergency PDU sessions bypass normal policy routing entirely; the Protocol Engineer agent's evaluation logic must explicitly exclude emergency-tagged sections of any design document from routing-optimization recommendations.
N-14. Lawful intercept signaling: LI-related signaling paths are excluded from this entire agent orchestration design by policy, not merely by omission, and any future extension proposal must re-affirm that exclusion explicitly.
N-15. Charging signaling: Nchf_ConvergedCharging signaling volume is high enough that any agent subscribing to it for evaluation purposes would need its own rate-limiting, independent of the rate-limiting already applied to the charging function itself.
N-16. AMF-initiated deregistration routing: network-initiated deregistration must route through the same AMF instance that owns the UE's current registration context, and any agent-visible telemetry about this path must be tagged as terminal, since no further routing decision follows it.
N-17. SMF session release signaling: the N4 session release procedure must complete before SMF reports session termination upstream; an agent evaluating post-hoc session logs must not assume termination is instantaneous with the release request.
N-18. UPF anchor relocation routing: when a UE moves far enough that its anchor UPF changes, the resulting routing update is one of the more disruptive events in the control plane and warrants its own dedicated evaluation category distinct from ordinary mobility handover.
N-19. PCF policy update signaling: an Npcf_SMPolicyControl_UpdateNotify signaling exchange can be triggered independently of any UE mobility event, purely from a change in subscriber policy, and an agent's routing evaluation must not conflate the two triggers.
N-20. AMF-UDM signaling: subscriber data retrieval from UDM during registration is a signaling exchange the orchestration layer must never be positioned to delay, since UDM lookups sit on the critical path of every initial registration.
N-21. NEF-exposed signaling: the Network Exposure Function's northbound APIs represent a signaling surface already exposed to third parties; any agent-generated routing advisory referencing NEF-exposed data must be held to the same third-party data-handling standard as NEF itself.
N-22. AF-influenced routing: application function requests for traffic influence (via PCF) constitute a routing input that originates outside the core network entirely, and the orchestration layer's evaluation logic must clearly label such inputs as externally sourced.
N-23. SMF-UPF N4 heartbeat signaling: periodic N4 association heartbeats are low-value signaling from an evaluation standpoint and should be explicitly excluded from any agent-visible signaling volume metric to avoid diluting more meaningful signals.
N-24. AMF paging signaling: paging messages sent to a UE in idle mode are broadcast-like in character and must never be represented, in any agent-visible summary, as though they were a targeted routing decision.
N-25. Network slice admission control signaling: NSSF's slice selection signaling determines which AMF set serves a UE for a given requested slice, and this is a routing decision point the Protocol Engineer agent's evaluation logic must treat with the same care as UPF selection.
N-26. AMF-to-AMF signaling during inter-AMF mobility: when a UE moves between AMF sets, the source and target AMFs exchange UE context directly, and this exchange must be modeled as a distinct signaling category from the N2 handover signaling described in touchpoint N-2.
N-27. SMF-initiated network-triggered service request signaling: SMF-triggered service requests for a UE in idle mode traverse a different signaling path than UE-triggered requests, and the routing evaluation logic must not treat the two paths as interchangeable.
N-28. UPF idle-mode buffering behavior: while not itself a signaling exchange, UPF's decision to buffer or discard downlink packets during paging is a routing-adjacent behavior that any future extension of this evaluation pipeline into the user plane would need to account for explicitly.
N-29. PCF-initiated policy re-evaluation signaling: a change in subscriber location can trigger PCF to re-evaluate an active session's policy without any explicit UE-initiated signaling, and this asynchronous trigger must be represented distinctly in any routing evaluation timeline.
N-30. AMF congestion control signaling: NAS-level congestion control back-off timers are themselves a signaling mechanism the orchestration layer must never interfere with, since they exist specifically to protect the core network during overload.
N-31. UDM-initiated subscriber data update signaling: UDM can push subscriber data changes to AMF and SMF asynchronously, and an agent evaluating routing decisions against a snapshot of subscriber data must record the snapshot's staleness bound explicitly.
N-32. AMF-to-NEF signaling for monitoring events: event-monitoring subscriptions between AMF and NEF represent a signaling class that, unlike ordinary session signaling, is explicitly intended for third-party consumption, and must be governed by stricter data-minimization rules.
N-33. SMF-PCF session policy association signaling: the initial policy association at session establishment is itself a routing-relevant signaling exchange, since the policy it negotiates directly constrains the UPF selection made moments later in the same session establishment procedure.
