import pytest

from scripts.research.v8_slow.slow import (Candidate, ObservationPacket, ScriptedSlowAgent,
                                           ValidatedSlowSystem, validate_decision)


def packet(trigger="periodic"):
    a = Candidate("A0", ("e1", "e2"), 12., 1.0, xy=((0, 0), (0, 10)))
    b = Candidate("A1", ("e1", "e3"), 15., .8, xy=((0, 0), (5, 10)))
    return ObservationPacket(trigger=trigger, task={"destination": "barn"},
                             pose=(0., 0., 0.), progress={"row": 1},
                             candidates=(a, b), current_route="A0")


def test_scripted_agent_selects_route_after_block():
    p = ObservationPacket("route_blocked", {"destination": "barn"}, (0., 0., 0.),
                          {"row": 1}, (Candidate("A0", ("e1",), 10., 1.0),
                                       Candidate("A1", ("e2",), 12., 1.5)),
                          current_route="A0", blocked_edges=("e1",))
    d = ValidatedSlowSystem(ScriptedSlowAgent()).decide(p)
    assert d.action == "select_route" and d.route_id == "A1"
    assert d.safety_authority == "local"


def test_upper_layer_cannot_hold():
    p = packet()
    with pytest.raises(ValueError, match="may not own stop"):
        validate_decision({"action": "continue", "hold": True, "reason": "x"}, p)


def test_target_must_stay_on_candidate():
    p = packet()
    with pytest.raises(ValueError, match="leaves"):
        validate_decision({"action": "next_skill", "route_id": "A0", "skill": "row_follow",
                           "target": [3., 5.], "route_xy": [[0., 0.], [0., 10.]],
                           "reason": "x"}, p)


def test_unknown_route_rejected():
    p = packet()
    with pytest.raises(ValueError, match="unknown route"):
        validate_decision({"action": "select_route", "route_id": "A9", "reason": "x"}, p)

def test_blocked_route_rejected():
    from dataclasses import replace
    p=replace(packet(),blocked_edges=('e2',))
    for raw in [dict(action='select_route',route_id='A0'),dict(action='continue')]:
        with pytest.raises(ValueError,match='blocked'):
            validate_decision(dict(raw,reason='test'),p)
