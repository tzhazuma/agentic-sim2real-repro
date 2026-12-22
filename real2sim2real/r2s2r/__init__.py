"""Minimal Real2Sim2Real closed-loop framework (Phase 0).

Pipeline: real reference frames -> ingest -> SceneSpec -> MuJoCo MJCF ->
verifier -> diff-revise (sandboxed) -> layout expansion -> latency-aware eval.
"""
__version__ = "0.1.0"
