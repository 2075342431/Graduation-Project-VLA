import math
from types import SimpleNamespace

import numpy as np

from scripts.research.v8_p2.safety_gate import SafetyGate


def scan(now, front):
    ranges = np.full(181, front)
    return SimpleNamespace(angle_min=-math.pi, angle_increment=math.pi/180,
                           ranges=ranges, header=SimpleNamespace(
                               stamp=SimpleNamespace(sec=int(now), nanosec=int((now%1)*1e9))))


def test_gate_holds_on_close_and_releases_with_hysteresis():
    gate = SafetyGate(stop_m=.31, release_m=.44, max_age_s=.45)
    assert gate.update(scan(10., .20), 10.).hold
    assert gate.update(scan(10.1, .38), 10.1).hold       # between stop and release
    assert not gate.update(scan(10.2, .50), 10.2).hold
    assert gate.update(scan(10.3, .25), 10.3).hold


def test_stale_or_missing_scan_fails_safe():
    gate = SafetyGate(max_age_s=.45)
    assert gate.update(None, 10.).reason == "no_scan"
    assert gate.update(scan(9., 5.), 10.).reason == "stale_scan"
    assert gate.update(scan(10., 5.), 10.).reason == "released"


def test_dead_scan_holds():
    gate = SafetyGate()
    s = scan(10., 5.)
    s.ranges[:] = float("nan")
    assert gate.update(s, 10.).reason == "sensor_dead"


def test_open_front_releases_instead_of_stalling():
    """Every forward beam past range_max is open space, not blindness."""
    gate = SafetyGate()
    assert not gate.update(scan(10., 5.), 10.).hold
    open_scan = scan(10.1, 5.)
    open_scan.ranges[152:] = np.inf            # guard cone sees nothing
    state = gate.update(open_scan, 10.1)
    assert state.reason == "no_return_in_range" and not state.hold


def test_scan_without_beam_in_cone_holds():
    gate = SafetyGate()
    s = scan(10., 5.)
    s.ranges = np.full(10, 5.)                 # +-5 deg only, no cone beams
    assert gate.update(s, 10.).reason == "blind_front_sector"

def test_invalid_front_only():
    for val in (np.nan, .02, -np.inf):
        msg = scan(10., 5.)
        msg.ranges[150:] = val
        assert SafetyGate().update(msg, 10.).hold
