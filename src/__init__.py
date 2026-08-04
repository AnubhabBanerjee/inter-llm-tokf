"""Agent entry points and pipeline orchestrator for the OKF pipeline.

Kept import-only (no executable statements at module scope) so that
`python -m src.agent_1_architect` style invocation and `run_pipeline.py`'s
subprocess-per-agent design both work without triggering model loads or
filesystem writes merely from importing this package.
"""
