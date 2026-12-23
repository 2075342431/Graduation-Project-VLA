import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.research.v8_topology.north_turn_input import PolicyTrace, laser_clearance


class InputTests(unittest.TestCase):
    def test_file_poll_uses_one_complete_packet_and_matching_twist(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/"predictions.jsonl"
            payload={"sim_s":2.0,"pose":[0,0,0],"goal":[1,0,0],
                     "candidates":[[[.2,0],[.4,0]]],"selected":0,"proposal":[.36,.03]}
            with path.open("wb") as stream:
                raw=json.dumps(payload).encode()
                stream.write(raw)
            trace=PolicyTrace(path)
            self.assertIsNone(trace.read(3.,(.36,.03)))
            with path.open("ab") as stream:
                stream.write(b"\n")
            self.assertIsNone(trace.read(3.1,(0.,0.)))
            self.assertEqual(trace.read(3.12,(.36,.03)).received_wall_s,3.1)
            with path.open("ab") as stream:
                stream.write(b"invalid\n")
            self.assertIsNone(trace.read(3.13,(.36,.03)))

    def test_laser_rejects_stale_and_front_obstruction_and_keeps_side_returns(self):
        ranges=np.full(360,np.inf)
        ranges[270]=.50
        scan=SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=10,nanosec=0)),
                             ranges=ranges,angle_min=-math.pi,angle_increment=math.pi/180,
                             range_min=.07,range_max=10.)
        check=laser_clearance(scan,(0.,0.,0.),10.10,(0.,0.))
        self.assertAlmostEqual(check(np.array([[0.,.1]])),.40)
        self.assertIsNone(laser_clearance(scan,(0.,0.,0.),10.5,(0.,0.)))
        ranges[180]=.49
        self.assertIsNone(laser_clearance(scan,(0.,0.,0.),10.10,(0.,0.)))


if __name__=="__main__":
    unittest.main()
