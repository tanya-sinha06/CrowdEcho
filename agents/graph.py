"""4-node LangGraph multi-agent orchestrator for crowd congestion triage and SOP dispatch."""

from __future__ import annotations

import base64
import json
import re
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from agents.llm_factory import get_llm
from agents.privacy_guard import anonymize_frame_for_vlm
from agents.state import CrowdIncidentState

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class CrowdEchoAgentOrchestrator:
    """Orchestrates Supervisor, Root-Cause Analyst, Tactical Planner, and Comms agents."""

    def __init__(
        self,
        sop_path: str | Path = PROJECT_ROOT / "config" / "venue_sop.json",
        cooldown_seconds: float = 45.0,
        llm: Any = None,
        risk_threshold: float = 65.0,
        anonymized_output_path: str | Path = PROJECT_ROOT
        / "shared_state"
        / "anonymized_snapshot.jpg",
    ) -> None:
        self.sop_path = Path(sop_path)
        self.cooldown_seconds = float(cooldown_seconds)
        self.risk_threshold = float(risk_threshold)
        self.anonymized_output_path = Path(anonymized_output_path)
        self._llm = llm
        self._last_triggered: dict[str, float] = {}

        with self.sop_path.open("r", encoding="utf-8") as fh:
            self.venue_sop: dict[str, Any] = json.load(fh)

        self._zones_by_id: dict[str, dict[str, Any]] = {
            str(zone["zone_id"]): zone for zone in self.venue_sop.get("zones", [])
        }
        self._graph = self._build_graph()

    def _get_llm(self) -> Any:
        if self._llm is None:
            self._llm = get_llm(temperature=0.2)
        return self._llm

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        if isinstance(response, str):
            return response
        content = getattr(response, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and "text" in block:
                    parts.append(str(block["text"]))
            return "\n".join(parts)
        return str(response)

    @classmethod
    def _parse_json_safe(
        cls, raw_response: Any, fallback: dict[str, Any]
    ) -> dict[str, Any]:
        text = cls._extract_response_text(raw_response).strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        candidate = match.group(0) if match else text
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                merged = dict(fallback)
                merged.update(parsed)
                return merged
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
        return dict(fallback)

    def _build_graph(self) -> Any:
        builder = StateGraph(CrowdIncidentState)
        builder.add_node("supervisor", self.supervisor_node)
        builder.add_node("analyst", self.analyst_node)
        builder.add_node("tactical", self.tactical_node)
        builder.add_node("comms", self.comms_node)

        builder.set_entry_point("supervisor")
        builder.add_conditional_edges(
            "supervisor",
            self._route_after_supervisor,
            {"analyst": "analyst", "end": END},
        )
        builder.add_edge("analyst", "tactical")
        builder.add_edge("tactical", "comms")
        builder.add_edge("comms", END)
        return builder.compile()

    @staticmethod
    def _route_after_supervisor(state: CrowdIncidentState) -> str:
        return "analyst" if state.get("should_trigger", False) else "end"

    def supervisor_node(self, state: CrowdIncidentState) -> dict[str, Any]:
        """Node 1: Validate zone existence, risk threshold (>=65), and cooldown."""
        trace = list(state.get("agent_trace", []))
        trace.append("supervisor_node")

        telemetry = state.get("telemetry", {})
        zones_telemetry = telemetry.get("zones", {})
        zone_id = str(state.get("triggered_zone_id", ""))

        if not zone_id or zone_id not in zones_telemetry:
            return {
                "should_trigger": False,
                "skip_reason": f"Zone {zone_id!r} not found in telemetry['zones'].",
                "agent_trace": trace,
            }

        zone_metrics = zones_telemetry[zone_id]
        risk_score = float(zone_metrics.get("risk_score", 0.0))
        if risk_score < self.risk_threshold:
            return {
                "should_trigger": False,
                "skip_reason": (
                    f"Zone {zone_id} risk_score={risk_score:.2f} below threshold "
                    f"{self.risk_threshold:.2f}."
                ),
                "agent_trace": trace,
            }

        now = time.monotonic()
        last_ts = self._last_triggered.get(zone_id)
        if last_ts is not None and (now - last_ts) < self.cooldown_seconds:
            remaining = self.cooldown_seconds - (now - last_ts)
            return {
                "should_trigger": False,
                "skip_reason": (
                    f"Zone {zone_id} is within {self.cooldown_seconds:.1f}s cooldown "
                    f"({remaining:.1f}s remaining)."
                ),
                "agent_trace": trace,
            }

        self._last_triggered[zone_id] = now
        return {
            "should_trigger": True,
            "skip_reason": "",
            "agent_trace": trace,
        }

    def analyst_node(self, state: CrowdIncidentState) -> dict[str, Any]:
        """Node 2: Privacy-blur snapshot, inspect adjacent zones, and diagnose root cause."""
        trace = list(state.get("agent_trace", []))
        trace.append("analyst_node")

        telemetry = state.get("telemetry", {})
        zone_id = str(state.get("triggered_zone_id", ""))
        snapshot_path = str(state.get("snapshot_path", ""))
        zone_sop = self._zones_by_id.get(zone_id, {})
        adjacent_ids = list(zone_sop.get("adjacent_zones", []))

        zones_telemetry = telemetry.get("zones", {})
        adjacent_telemetry = {
            adj_id: zones_telemetry.get(adj_id, {}) for adj_id in adjacent_ids
        }

        anonymized_path = ""
        image_b64 = ""
        if snapshot_path and Path(snapshot_path).exists():
            anonymized_path = anonymize_frame_for_vlm(
                frame_path=snapshot_path,
                output_path=self.anonymized_output_path,
                telemetry=telemetry,
            )
            image_b64 = base64.b64encode(Path(anonymized_path).read_bytes()).decode(
                "ascii"
            )

        fallback_analysis: dict[str, Any] = {
            "diagnosis": (
                f"High density/slow flow congestion in {zone_sop.get('name', zone_id)}."
            ),
            "confidence": 0.75,
            "contributing_zones": adjacent_ids,
            "visual_obstruction_detected": False,
        }

        prompt_text = (
            "You are the CrowdEcho Root-Cause Analyst.\n"
            f"Triggered zone: {zone_id} ({zone_sop.get('name', zone_id)})\n"
            f"Triggered zone telemetry: {json.dumps(zones_telemetry.get(zone_id, {}))}\n"
            f"Adjacent zones telemetry: {json.dumps(adjacent_telemetry)}\n"
            "Return ONLY a JSON object with exact keys: "
            '{"diagnosis": str, "confidence": float, "contributing_zones": list[str], '
            '"visual_obstruction_detected": bool}.'
        )

        content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        if image_b64:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                }
            )

        messages = [
            SystemMessage(
                content="Analyze station crowd congestion strictly from telemetry and anonymized scene context."
            ),
            HumanMessage(content=content),
        ]

        try:
            response = self._get_llm().invoke(messages)
            analysis = self._parse_json_safe(response, fallback_analysis)
        except Exception:
            analysis = fallback_analysis

        return {
            "anonymized_snapshot_path": anonymized_path,
            "root_cause_analysis": analysis,
            "agent_trace": trace,
        }

    def tactical_node(self, state: CrowdIncidentState) -> dict[str, Any]:
        """Node 3: Rank SOP actions and select diversion exits using adjacent occupancy."""
        trace = list(state.get("agent_trace", []))
        trace.append("tactical_node")

        telemetry = state.get("telemetry", {})
        zone_id = str(state.get("triggered_zone_id", ""))
        zone_sop = self._zones_by_id.get(zone_id, {})
        sop_actions = list(zone_sop.get("sop_actions", []))
        alternate_exits = list(zone_sop.get("alternate_exits", []))
        adjacent_ids = list(zone_sop.get("adjacent_zones", []))

        zones_telemetry = telemetry.get("zones", {})
        adjacent_occupancy = {
            adj_id: {
                "person_count": zones_telemetry.get(adj_id, {}).get("person_count", 0),
                "density_sqm": zones_telemetry.get(adj_id, {}).get("density_sqm", 0.0),
                "level": zones_telemetry.get(adj_id, {}).get("level", "GREEN"),
            }
            for adj_id in adjacent_ids
        }

        fallback_plan: dict[str, Any] = {
            "ranked_actions": sop_actions[:3]
            if sop_actions
            else ["Deploy station marshals to meter crowd inflow."],
            "recommended_alternate_exits": alternate_exits,
            "estimated_clearance_mins": 8,
        }

        prompt = (
            "You are the CrowdEcho Tactical Diversion Planner.\n"
            f"Triggered zone: {zone_id} ({zone_sop.get('name', zone_id)})\n"
            f"Root-cause analysis: {json.dumps(state.get('root_cause_analysis', {}))}\n"
            f"SOP actions: {json.dumps(sop_actions)}\n"
            f"Alternate exits: {json.dumps(alternate_exits)}\n"
            f"Adjacent zone occupancy: {json.dumps(adjacent_occupancy)}\n"
            "Return ONLY a JSON object with exact keys: "
            '{"ranked_actions": list[str], "recommended_alternate_exits": list[str], '
            '"estimated_clearance_mins": int}.'
        )
        messages = [
            SystemMessage(
                content="Produce an actionable crowd diversion plan grounded strictly in venue SOP."
            ),
            HumanMessage(content=prompt),
        ]

        try:
            response = self._get_llm().invoke(messages)
            tactical_plan = self._parse_json_safe(response, fallback_plan)
        except Exception:
            tactical_plan = fallback_plan

        return {
            "tactical_plan": tactical_plan,
            "agent_trace": trace,
        }

    def comms_node(self, state: CrowdIncidentState) -> dict[str, Any]:
        """Node 4: Draft calm PA announcement, security dispatch alert, and summary."""
        trace = list(state.get("agent_trace", []))
        trace.append("comms_node")

        zone_id = str(state.get("triggered_zone_id", ""))
        zone_sop = self._zones_by_id.get(zone_id, {})
        zone_name = str(zone_sop.get("name", zone_id))
        tactical_plan = state.get("tactical_plan", {})
        exits = tactical_plan.get(
            "recommended_alternate_exits", zone_sop.get("alternate_exits", [])
        )
        exits_str = ", ".join(str(x) for x in exits) if exits else "nearest alternate exits"

        fallback_comms: dict[str, Any] = {
            "pa_announcement_script": (
                f"Attention passengers: for smoother movement, please follow staff "
                f"guidance away from {zone_name} and use {exits_str}."
            ),
            "security_dispatch_alert": (
                f"DISPATCH: Congestion alert in {zone_name} ({zone_id}). "
                f"Execute top SOP action and open {exits_str}."
            ),
            "incident_summary": (
                f"High crowd risk detected in {zone_name}; diversion toward {exits_str} initiated."
            ),
        }

        prompt = (
            "You are the CrowdEcho Communications & Operator Copilot.\n"
            f"Zone: {zone_name} ({zone_id})\n"
            f"Root-cause analysis: {json.dumps(state.get('root_cause_analysis', {}))}\n"
            f"Tactical plan: {json.dumps(tactical_plan)}\n"
            "Return ONLY a JSON object with exact keys: "
            '{"pa_announcement_script": str, "security_dispatch_alert": str, '
            '"incident_summary": str}.'
        )
        messages = [
            SystemMessage(
                content="Draft calm, clear public announcements and concise security dispatch instructions."
            ),
            HumanMessage(content=prompt),
        ]

        try:
            response = self._get_llm().invoke(messages)
            comms_output = self._parse_json_safe(response, fallback_comms)
        except Exception:
            comms_output = fallback_comms

        return {
            "comms_output": comms_output,
            "agent_trace": trace,
        }

    def process_telemetry(
        self,
        telemetry: dict[str, Any],
        snapshot_path: str = "shared_state/latest_frame.jpg",
    ) -> CrowdIncidentState:
        """Select highest-risk zone from telemetry and execute the LangGraph workflow."""
        zones = telemetry.get("zones", {})
        triggered_zone_id = ""
        highest_risk = -1.0

        for zid, payload in zones.items():
            score = float(payload.get("risk_score", 0.0))
            if score > highest_risk:
                highest_risk = score
                triggered_zone_id = str(zid)

        initial_state: CrowdIncidentState = {
            "telemetry": telemetry,
            "triggered_zone_id": triggered_zone_id,
            "snapshot_path": str(snapshot_path),
            "anonymized_snapshot_path": "",
            "should_trigger": False,
            "skip_reason": "",
            "root_cause_analysis": {},
            "tactical_plan": {},
            "comms_output": {},
            "agent_trace": [],
        }
        result: CrowdIncidentState = self._graph.invoke(initial_state)
        return result

    def answer_operator_query(
        self,
        question: str,
        telemetry: dict[str, Any],
        latest_incident: dict[str, Any] | None = None,
    ) -> str:
        """Sanitize operator question (max 500 chars) and answer grounded in live data."""
        cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", str(question)).strip()
        sanitized_question = cleaned[:500]
        if not sanitized_question:
            return "Please enter a valid operational question."

        sop_summary = {
            "venue_id": self.venue_sop.get("venue_id"),
            "venue_name": self.venue_sop.get("venue_name"),
            "zones": [
                {
                    "zone_id": z.get("zone_id"),
                    "name": z.get("name"),
                    "max_safe_density_sqm": z.get("max_safe_density_sqm"),
                    "adjacent_zones": z.get("adjacent_zones", []),
                    "alternate_exits": z.get("alternate_exits", []),
                    "sop_actions": z.get("sop_actions", []),
                }
                for z in self.venue_sop.get("zones", [])
            ],
        }

        messages = [
            SystemMessage(
                content=(
                    "You are the CrowdEcho Security Copilot. Answer strictly using the "
                    "provided live telemetry, venue SOP, and latest incident record. "
                    "Do not invent exits, zones, or metrics."
                )
            ),
            HumanMessage(
                content=(
                    f"Operator question: {sanitized_question}\n\n"
                    f"Live telemetry: {json.dumps(telemetry)}\n\n"
                    f"Venue SOP: {json.dumps(sop_summary)}\n\n"
                    f"Latest incident: {json.dumps(latest_incident or {})}"
                )
            ),
        ]
        response = self._get_llm().invoke(messages)
        return self._extract_response_text(response).strip()
