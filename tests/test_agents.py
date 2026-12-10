"""Unit and integration tests for CrowdEcho cold-path privacy guard, LLM factory, and LangGraph crew."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from langchain_core.messages import AIMessage

from agents import (
    CrowdEchoAgentOrchestrator,
    MissingAPIKeyError,
    anonymize_frame_for_vlm,
    get_llm,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENUE_SOP_PATH = PROJECT_ROOT / "config" / "venue_sop.json"


class _MockLLM:
    """Deterministic mock LLM runnable capturing prompts and returning JSON/text responses."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[Any] = []

    def invoke(self, messages: Any) -> AIMessage:
        self.calls.append(messages)
        if not self._responses:
            raise AssertionError("Mock LLM received more calls than expected.")
        return AIMessage(content=self._responses.pop(0))


def _sample_telemetry(risk_score: float, zone_id: str = "zone_platform_bridge") -> dict[str, Any]:
    """Build valid telemetry payload matching shared_state/telemetry.json schema."""
    level = "GREEN" if risk_score < 40.0 else ("YELLOW" if risk_score < 70.0 else "RED")
    zones: dict[str, dict[str, Any]] = {
        "zone_platform_bridge": {
            "name": "Platform Overbridge",
            "person_count": 4,
            "density_sqm": 0.4,
            "avg_velocity_ms": 1.2,
            "counter_flow_ratio": 0.0,
            "dwell_seconds": 0.0,
            "risk_score": 12.0,
            "level": "GREEN",
        },
        "zone_north_exit": {
            "name": "North Exit Concourse",
            "person_count": 6,
            "density_sqm": 0.5,
            "avg_velocity_ms": 1.1,
            "counter_flow_ratio": 0.05,
            "dwell_seconds": 0.0,
            "risk_score": 15.0,
            "level": "GREEN",
        },
        "zone_ticket_hall": {
            "name": "Main Ticket Hall",
            "person_count": 10,
            "density_sqm": 0.6,
            "avg_velocity_ms": 1.0,
            "counter_flow_ratio": 0.1,
            "dwell_seconds": 0.0,
            "risk_score": 18.0,
            "level": "GREEN",
        },
    }
    zones[zone_id]["risk_score"] = risk_score
    zones[zone_id]["level"] = level
    if risk_score >= 65.0:
        zones[zone_id]["person_count"] = 165
        zones[zone_id]["density_sqm"] = 3.44
        zones[zone_id]["avg_velocity_ms"] = 0.25
        zones[zone_id]["dwell_seconds"] = 22.0
    return {
        "timestamp": "2026-12-10T14:20:00+00:00",
        "station_id": "station_central_01",
        "fps": 38.5,
        "total_persons": sum(z["person_count"] for z in zones.values()),
        "zones": zones,
        "active_alerts": [],
    }


def _create_synthetic_person_image(path: Path) -> tuple[int, int, int, int]:
    """Create a 640x480 image with a high-contrast textured head/face region."""
    img = np.full((480, 640, 3), 180, dtype=np.uint8)
    # Person bounding box [240, 80, 400, 420]
    x1, y1, x2, y2 = 240, 80, 400, 420
    # Torso
    cv2.rectangle(img, (265, 195), (375, 420), (50, 90, 140), thickness=-1)
    # Head circle + sharp high-frequency facial/eye/mouth features in top head band
    cv2.circle(img, (320, 138), 46, (210, 185, 165), thickness=-1)
    cv2.rectangle(img, (295, 118), (312, 130), (15, 15, 15), thickness=-1)
    cv2.rectangle(img, (328, 118), (345, 130), (15, 15, 15), thickness=-1)
    cv2.rectangle(img, (302, 152), (338, 164), (30, 30, 30), thickness=-1)
    # High-contrast checkerboard inside head band so blur measurably alters pixels
    for gy in range(95, 175, 10):
        for gx in range(280, 360, 10):
            if ((gx + gy) // 10) % 2 == 0:
                img[gy : gy + 5, gx : gx + 5] = (20, 20, 20)

    cv2.imwrite(str(path), img)
    return (x1, y1, x2, y2)


def test_anonymize_frame_for_vlm(tmp_path: Path) -> None:
    """Verify privacy guard creates anonymized output and genuinely blurs head region."""
    src_path = tmp_path / "raw_snapshot.jpg"
    out_path = tmp_path / "anonymized_snapshot.jpg"
    bbox = _create_synthetic_person_image(src_path)

    result_path = anonymize_frame_for_vlm(
        frame_path=str(src_path),
        output_path=str(out_path),
        telemetry={"person_bboxes": [list(bbox)]},
    )

    assert Path(result_path).exists()
    orig = cv2.imread(str(src_path))
    blurred = cv2.imread(str(out_path))
    assert orig is not None and blurred is not None
    assert orig.shape == blurred.shape

    x1, y1, x2, y2 = bbox
    head_y2 = y1 + int((y2 - y1) * 0.35)
    head_orig = orig[y1:head_y2, x1:x2].astype(np.float32)
    head_blur = blurred[y1:head_y2, x1:x2].astype(np.float32)
    mean_abs_diff = float(np.mean(np.abs(head_orig - head_blur)))
    assert mean_abs_diff > 5.0


def test_supervisor_threshold_and_cooldown_gating(tmp_path: Path) -> None:
    """Verify supervisor skips risk < 65, triggers >= 65, and enforces cooldown."""
    orchestrator = CrowdEchoAgentOrchestrator(
        sop_path=VENUE_SOP_PATH,
        cooldown_seconds=45.0,
        llm=_MockLLM([]),
        anonymized_output_path=tmp_path / "anon.jpg",
    )

    # Below threshold (risk=45) -> skip
    low_result = orchestrator.supervisor_node(
        {
            "telemetry": _sample_telemetry(45.0),
            "triggered_zone_id": "zone_platform_bridge",
            "agent_trace": [],
        }
    )
    assert low_result["should_trigger"] is False
    assert "below threshold" in low_result["skip_reason"]

    # First high-risk event (risk=78) -> trigger
    first_high = orchestrator.supervisor_node(
        {
            "telemetry": _sample_telemetry(78.0),
            "triggered_zone_id": "zone_platform_bridge",
            "agent_trace": [],
        }
    )
    assert first_high["should_trigger"] is True
    assert first_high["skip_reason"] == ""

    # Immediate second high-risk event (risk=82) on same zone -> cooldown skip
    second_high = orchestrator.supervisor_node(
        {
            "telemetry": _sample_telemetry(82.0),
            "triggered_zone_id": "zone_platform_bridge",
            "agent_trace": [],
        }
    )
    assert second_high["should_trigger"] is False
    assert "cooldown" in second_high["skip_reason"]


def test_full_four_node_langgraph_execution(tmp_path: Path) -> None:
    """Run all 4 LangGraph nodes end-to-end with a mocked multimodal LLM."""
    snap_path = tmp_path / "latest_frame.jpg"
    anon_path = tmp_path / "anonymized_snapshot.jpg"
    bbox = _create_synthetic_person_image(snap_path)

    analyst_json = json.dumps(
        {
            "diagnosis": "Inbound platform surge colliding with narrow bridge stairwell.",
            "confidence": 0.89,
            "contributing_zones": ["zone_ticket_hall", "zone_north_exit"],
            "visual_obstruction_detected": True,
        }
    )
    tactical_json = (
        "```json\n"
        + json.dumps(
            {
                "ranked_actions": [
                    "Switch Platform Overbridge digital signage to one-way egress toward South Footbridge.",
                    "Deploy two station marshals to the bridge stairwell landing to meter incoming platform foot traffic.",
                ],
                "recommended_alternate_exits": [
                    "South Footbridge (Platforms 4-6)",
                    "West Subway Underpass",
                ],
                "estimated_clearance_mins": 6,
            }
        )
        + "\n```"
    )
    comms_json = json.dumps(
        {
            "pa_announcement_script": "Passengers on Platform Overbridge, please proceed calmly toward the South Footbridge or West Subway Underpass.",
            "security_dispatch_alert": "ALERT zone_platform_bridge: Deploy 2 marshals to stairwell landing and meter turnstiles.",
            "incident_summary": "Platform Overbridge reached 78.5 risk score; diversion to South Footbridge active.",
        }
    )

    mock_llm = _MockLLM([analyst_json, tactical_json, comms_json])
    orchestrator = CrowdEchoAgentOrchestrator(
        sop_path=VENUE_SOP_PATH,
        cooldown_seconds=45.0,
        llm=mock_llm,
        anonymized_output_path=anon_path,
    )

    telemetry = _sample_telemetry(78.5, zone_id="zone_platform_bridge")
    telemetry["person_bboxes"] = [list(bbox)]

    final_state = orchestrator.process_telemetry(
        telemetry=telemetry,
        snapshot_path=str(snap_path),
    )

    assert final_state["should_trigger"] is True
    assert final_state["triggered_zone_id"] == "zone_platform_bridge"
    assert final_state["agent_trace"] == [
        "supervisor_node",
        "analyst_node",
        "tactical_node",
        "comms_node",
    ]
    assert Path(final_state["anonymized_snapshot_path"]).exists()

    rca = final_state["root_cause_analysis"]
    assert rca["confidence"] == pytest.approx(0.89)
    assert rca["visual_obstruction_detected"] is True
    assert "zone_ticket_hall" in rca["contributing_zones"]

    plan = final_state["tactical_plan"]
    assert len(plan["ranked_actions"]) == 2
    assert "South Footbridge (Platforms 4-6)" in plan["recommended_alternate_exits"]
    assert plan["estimated_clearance_mins"] == 6

    comms = final_state["comms_output"]
    assert "South Footbridge" in comms["pa_announcement_script"]
    assert "zone_platform_bridge" in comms["security_dispatch_alert"]
    assert len(mock_llm.calls) == 3


def test_answer_operator_query_grounded(tmp_path: Path) -> None:
    """Verify operator query sanitization and grounded LLM invocation."""
    mock_llm = _MockLLM(
        [
            "Zone Platform Overbridge has risk score 78.5 (RED). Divert commuters to South Footbridge (Platforms 4-6)."
        ]
    )
    orchestrator = CrowdEchoAgentOrchestrator(
        sop_path=VENUE_SOP_PATH,
        llm=mock_llm,
        anonymized_output_path=tmp_path / "anon.jpg",
    )

    long_question = "Which exit should we open right now?\n\x00" + ("x" * 700)
    reply = orchestrator.answer_operator_query(
        question=long_question,
        telemetry=_sample_telemetry(78.5),
        latest_incident={"zone_id": "zone_platform_bridge", "risk_score": 78.5},
    )

    assert "South Footbridge" in reply
    assert len(mock_llm.calls) == 1
    human_content = str(mock_llm.calls[0][1].content)
    assert "station_central_01" in human_content
    assert "South Footbridge (Platforms 4-6)" in human_content
    # Ensure question portion was capped at 500 chars
    question_line = human_content.splitlines()[0]
    assert len(question_line) <= len("Operator question: ") + 500


def test_get_llm_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MissingAPIKeyError when GEMINI_API_KEY is missing or placeholder."""
    monkeypatch.setenv("GEMINI_API_KEY", "your_api_key_here")
    with pytest.raises(MissingAPIKeyError):
        get_llm()

    monkeypatch.setenv("GEMINI_API_KEY", "")
    with pytest.raises(MissingAPIKeyError):
        get_llm()
