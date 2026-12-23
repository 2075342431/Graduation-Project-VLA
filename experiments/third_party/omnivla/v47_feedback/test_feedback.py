import unittest
from feedback import Feedback


class TestFeedback(unittest.TestCase):
    def run_case(self, command=(0,0), **kw):
        monitor = Feedback('one','stop')
        for t in [0,.5,1,1.5,2]:
            row = monitor.observe(t,0,0,command=command,**kw)
        return row

    def test_stop_without_goal(self):
        r = self.run_case(risk=False,prediction={'completion':.99})
        self.assertTrue(r['execution']['vehicle_stopped'])
        self.assertFalse(r['execution']['skill_completed'])

    def test_stuck(self):
        self.assertEqual(self.run_case((.3,0))['status'],'stuck')

    def test_deviation(self):
        self.assertEqual(self.run_case(deviation=.5)['status'],'deviated')

    def test_goal(self):
        self.assertEqual(self.run_case(goal_ok=True,risk=False)['status'],'completed')
        self.assertFalse(self.run_case(goal_ok=True)['execution']['skill_completed'])

    def test_hazard(self):
        self.assertEqual(self.run_case(risk=True,goal_ok=True)['status'],'blocked')
        self.assertEqual(self.run_case(contact=True,goal_ok=True)['status'],'emergency_stop')

    def test_gap(self):
        f=Feedback('next','stop')
        for t in [0,.5,1.5]:
            r=f.observe(t,0,0,command=(0,0),risk=False,goal_ok=True)
        self.assertFalse(r['execution']['vehicle_stopped'])
