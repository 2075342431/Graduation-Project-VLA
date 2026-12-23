"""每个任务独立维护观测时间窗。返回内存字典，无通信与文件依赖。"""
import math


class Feedback:
    def __init__(self, task_id, skill):
        self.task_id = task_id
        self.skill = skill
        self.last = None
        self.since = {}
        self.contact = False

    def _duration(self, name, active, t):
        if not active:
            self.since.pop(name, None)
            return 0.
        return t - self.since.setdefault(name, t)

    def observe(self, t, v, w, *, command, prediction=None, risk=None,
                contact=False, deviation=None, goal_ok=None, failure=None,
                blocked=False, terminal=False):
        """t 以秒计，v 和 w 为实测值，command 为执行指令。goal_ok 由技能验收器提供。"""
        if not all(map(math.isfinite, (t, v, w, *command))):
            raise ValueError("无效运动数据")
        if self.last is not None:
            if t <= self.last:
                raise ValueError("时间必须递增")
            if t - self.last > .55:
                self.since.clear()
        self.last = t
        self.contact |= bool(contact)
        quiet = abs(v) <= .05 and abs(w) <= .08
        stopped = self._duration('still', quiet, t) >= 1 - 1e-6
        moving_cmd = abs(command[0]) > .05 or abs(command[1]) > .08
        stuck = self._duration('stuck', quiet and moving_cmd and not blocked, t) >= 2
        qualified = self._duration('goal', quiet and bool(goal_ok) and not moving_cmd
                                   and not blocked and risk is not None and not risk, t)
        deviated = None if deviation is None else bool(abs(deviation) > .35)
        reason = None
        if self.contact:
            status, reason = 'emergency_stop', 'contact'
        elif blocked or risk:
            status, reason = 'blocked', 'obstacle'
        elif failure:
            status, reason = 'failed', failure
        elif stuck:
            status, reason = 'stuck', 'command_without_motion'
        elif deviated:
            status, reason = 'deviated', 'off_path'
        elif qualified >= 1 - 1e-6:
            status = 'completed'
        elif terminal:
            status, reason = 'failed', 'unverified_goal'
        elif not moving_cmd:
            status = 'holding' if stopped else 'braking'
        else:
            status = 'executing'
        p = prediction or {}
        path = p.get('path')
        return dict(task_id=self.task_id, skill=self.skill, time_s=float(t),
                    status=status, failure_reason=reason,
                    need_replan=status in ('failed','stuck','deviated','blocked'),
                    prediction=dict(speed=p.get('speed'), angular=p.get('angular'),
                                    stop_probability=p.get('stop'),
                                    completion_probability=p.get('completion'),
                                    trajectory=None if path is None else [a[:4] for a in path],
                                    future_speed=None if path is None else [a[4] for a in path]),
                    execution=dict(speed=float(v), angular=float(w),
                                   command=list(map(float, command)),
                                   vehicle_stopped=bool(stopped), skill_completed=status=='completed',
                                   stuck=bool(stuck), deviated=deviated),
                    safety=dict(collision_risk=True if self.contact else risk,
                                contact=self.contact))
