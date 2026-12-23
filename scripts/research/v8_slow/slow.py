"""Event-driven slow system over A*-derived topology candidates.

This module deliberately has no authority to stop the vehicle.  It consumes a
structured observation packet, optionally asks a VLM for a decision, validates
that decision against local geometry, and returns advice.  The lower-layer
``SafetyGate`` owns every protective hold.
"""
from dataclasses import dataclass, field
import json
import math

import numpy as np

TRIGGERS = {"new_instruction", "subgoal_done", "protective_stop",
            "route_blocked", "evidence_conflict", "periodic"}
ACTIONS = {"continue", "select_route", "next_skill", "request_memory", "report_conflict"}
SKILLS = {"row_follow", "headland_turn", "dock", "transit", "inspect", "wait_local_safety"}
FORBIDDEN_KEYS = {"hold", "stop", "safety_stop", "cmd_vel", "emergency_stop"}


@dataclass(frozen=True)
class Candidate:
    route_id: str
    edges: tuple
    length_m: float
    clearance_m: float
    divergence: tuple | None = None
    skill: str = "transit"
    xy: tuple = ()

    @classmethod
    def from_route(cls, route_id, route, skill="transit"):
        return cls(route_id=str(route_id), edges=tuple(route.get("edges", ())),
                   length_m=float(route["length"]), clearance_m=float(route["clearance"]),
                   divergence=route.get("divergence"), skill=skill,
                   xy=tuple(tuple(map(float, p)) for p in route.get("xy", ())))


@dataclass(frozen=True)
class ObservationPacket:
    trigger: str
    task: dict
    pose: tuple
    progress: dict
    candidates: tuple
    memory_hits: tuple = ()
    current_route: str | None = None
    current_edge: str | None = None
    blocked_edges: tuple = ()
    last_decision: dict | None = None

    def __post_init__(self):
        if self.trigger not in TRIGGERS:
            raise ValueError(f"unknown trigger {self.trigger!r}")
        if not self.candidates:
            raise ValueError("at least one candidate is required")


@dataclass(frozen=True)
class Decision:
    action: str
    route_id: str | None
    skill: str | None
    target: tuple | None
    confidence: float
    reason: str
    evidence: tuple = ()
    safety_authority: str = "local"
    raw: dict = field(default_factory=dict, compare=False)

    def as_dict(self):
        return {"action": self.action, "route_id": self.route_id, "skill": self.skill,
                "target": list(self.target) if self.target is not None else None,
                "confidence": round(self.confidence, 4), "reason": self.reason,
                "evidence": list(self.evidence), "safety_authority": self.safety_authority}


def _finite_xy(value):
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("target must be [x, y]")
    xy = (float(value[0]), float(value[1]))
    if not all(math.isfinite(v) for v in xy):
        raise ValueError("target must be finite")
    return xy


def distance_to_polyline(point, polyline):
    """Metric distance from ``point`` to a polyline given as [[x, y], ...]."""
    points = np.asarray(polyline, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points):
        raise ValueError("polyline must be N x 2")
    if len(points) == 1:
        return float(np.linalg.norm(np.asarray(point, float) - points[0]))
    a, b = points[:-1], points[1:]
    delta = b - a
    denom = np.maximum((delta * delta).sum(1), 1e-12)
    t = np.clip(((np.asarray(point, float) - a) * delta).sum(1) / denom, 0., 1.)
    nearest = a + t[:, None] * delta
    return float(np.linalg.norm(nearest - np.asarray(point, float), axis=1).min())


def validate_decision(raw, packet, *, corridor_m=1.2):
    """Validate a model-produced decision against the current local packet.

    Rejects any attempt by the upper layer to own a stop.  A target is accepted
    only if it is close to the chosen candidate polyline in the packet.
    """
    if not isinstance(raw, dict):
        raise ValueError("decision must be a JSON object")
    bad = FORBIDDEN_KEYS.intersection(raw)
    if bad:
        raise ValueError(f"upper layer may not own stop fields: {sorted(bad)}")
    action = raw.get("action")
    if action not in ACTIONS:
        raise ValueError(f"unknown action {action!r}")
    by_id = {c.route_id: c for c in packet.candidates}
    route_id = raw.get("route_id")
    if action in {"select_route", "next_skill"} and route_id is None:
        raise ValueError("route_id is required for select_route/next_skill")
    if route_id is not None and route_id not in by_id:
        raise ValueError(f"unknown route_id {route_id!r}")
    selected = route_id or (packet.current_route if action=="continue" else None)
    if selected and (selected not in by_id or set(by_id[selected].edges).intersection(packet.blocked_edges)):
        raise ValueError("blocked or missing route")
    skill = raw.get("skill")
    if skill is not None and skill not in SKILLS:
        raise ValueError(f"unknown skill {skill!r}")
    target = _finite_xy(raw.get("target"))
    if target is not None:
        if route_id is None:
            raise ValueError("target requires a route_id")
        polyline = by_id[route_id].xy
        if polyline is None:
            raise ValueError("target validation requires route_xy from the packet")
        if distance_to_polyline(target, polyline) > corridor_m:
            raise ValueError("target leaves the selected candidate corridor")
    confidence = float(raw.get("confidence", .5))
    if not math.isfinite(confidence) or not 0. <= confidence <= 1.:
        raise ValueError("confidence must be in [0, 1]")
    reason = raw.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason is required")
    evidence = raw.get("evidence", ())
    if not isinstance(evidence, (list, tuple)) or any(not isinstance(e, str) for e in evidence):
        raise ValueError("evidence must be a list of strings")
    return Decision(action=action, route_id=route_id, skill=skill, target=target,
                    confidence=confidence, reason=reason[:400], evidence=tuple(evidence[:12]),
                    raw=dict(raw))


def build_prompt(packet):
    """Provider-facing prompt for task/memory/route/skill decision, not a gate."""
    candidates = [{"route_id": c.route_id, "edges": list(c.edges), "length_m": c.length_m,
                   "clearance_m": c.clearance_m, "divergence": c.divergence, "skill": c.skill}
                  for c in packet.candidates]
    body = {
        "trigger": packet.trigger, "task": packet.task, "pose": packet.pose,
        "progress": packet.progress, "current_route": packet.current_route,
        "current_edge": packet.current_edge, "blocked_edges": list(packet.blocked_edges),
        "memory_hits": list(packet.memory_hits), "candidates": candidates,
        "last_decision": packet.last_decision,
    }
    return (
        "你是农业机器人慢系统。根据任务、记忆命中和本地 A* 拓扑候选做决策。"
        "只输出 JSON，字段：action(continue|select_route|next_skill|request_memory|report_conflict)、"
        "route_id、skill(row_follow|headland_turn|dock|transit|inspect|wait_local_safety)、"
        "target([x,y] 或 null)、confidence(0..1)、reason、evidence(字符串数组)。"
        "你不拥有停车权：禁止输出 hold/stop/cmd_vel/safety_stop。"
        "若候选都不安全，输出 report_conflict 或 wait_local_safety，由下层 LiDAR 安全门决定是否停车。\n"
        + json.dumps(body, ensure_ascii=False, sort_keys=True)
    )


class ScriptedSlowAgent:
    """Deterministic offline policy used to replay the 8 P2 episodes."""

    def decide(self, packet):
        if packet.trigger == "protective_stop":
            return {"action": "continue", "route_id": packet.current_route,
                    "skill": "wait_local_safety", "target": None, "confidence": 1.,
                    "reason": "local safety gate owns resume", "evidence": []}
        if packet.trigger == "evidence_conflict":
            return {"action": "request_memory", "route_id": packet.current_route,
                    "skill": "inspect", "target": None, "confidence": .6,
                    "reason": "conflicting visual evidence; retrieve more landmarks", "evidence": []}
        if packet.trigger == "route_blocked":
            blocked = set(packet.blocked_edges)
            usable = [c for c in packet.candidates if not blocked.intersection(c.edges)]
            if not usable:
                return {"action": "report_conflict", "route_id": None,
                        "skill": "wait_local_safety", "target": None, "confidence": .9,
                        "reason": "no candidate avoids blocked edges; local gate decides motion",
                        "evidence": []}
            best = max(usable, key=lambda c: (c.clearance_m, -c.length_m))
            return {"action": "select_route", "route_id": best.route_id,
                    "skill": best.skill, "target": None, "confidence": .8,
                    "reason": "route blocked; choose widest remaining candidate",
                    "evidence": list(best.edges)}
        current = next((c for c in packet.candidates if c.route_id == packet.current_route), packet.candidates[0])
        return {"action": "continue", "route_id": current.route_id,
                "skill": current.skill, "target": None, "confidence": .95,
                "reason": "progress is consistent; keep current candidate",
                "evidence": list(current.edges)}


class ValidatedSlowSystem:
    """Wrap any model backend with local schema and geometry checks."""

    def __init__(self, backend, corridor_m=1.2):
        self.backend = backend
        self.corridor_m = float(corridor_m)

    def decide(self, packet):
        raw = self.backend.decide(packet)
        if not isinstance(raw, dict):
            raise ValueError("backend must return a JSON object")
        # Attach the selected candidate's polyline for target validation.  The
        # backend may echo it, but local code never trusts a model-provided map.
        if raw.get("route_id"):
            chosen = next((c for c in packet.candidates if c.route_id == raw["route_id"]), None)
            if chosen is not None and chosen.xy:
                raw = dict(raw)
                raw["route_xy"] = chosen.xy
        return validate_decision(raw, packet, corridor_m=self.corridor_m)
