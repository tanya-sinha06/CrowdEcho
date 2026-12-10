"""LangGraph state schema for CrowdEcho cold-path multi-agent incident handling."""

from __future__ import annotations

from typing import Any, TypedDict


class CrowdIncidentState(TypedDict, total=False):
    """Shared state passed across the 4-node LangGraph congestion triage crew."""

    telemetry: dict[str, Any]
    triggered_zone_id: str
    snapshot_path: str
    anonymized_snapshot_path: str
    should_trigger: bool
    skip_reason: str
    root_cause_analysis: dict[str, Any]
    tactical_plan: dict[str, Any]
    comms_output: dict[str, Any]
    agent_trace: list[str]
