import logging
from collections import namedtuple
from datetime import datetime
from datetime import timedelta

logger = logging.getLogger(__name__)
Action = namedtuple('scenario_action', ['meal'])


class Scenario(object):
    def __init__(self, start_time):
        self.start_time = start_time

    def get_action(self, t):
        raise NotImplementedError

    def get_modifiers(self, t):
        """
        Optional disturbance modifiers (e.g., stress/exercise) evaluated at time t.
        Should return a dict of parameter modifications to be applied inside the
        patient model for this step. Default: no modifiers.
        """
        return {}

    def reset(self):
        raise NotImplementedError


class CustomScenario(Scenario):
    def __init__(self, start_time, scenario):
        '''
        scenario - a list of tuples (time, action), where time is a datetime or
                   timedelta or double, action is a namedtuple defined by
                   scenario.Action. When time is a timedelta, it is
                   interpreted as the time of start_time + time. Time in double
                   type is interpreted as time in timedelta with unit of hours
        '''
        Scenario.__init__(self, start_time=start_time)
        self.scenario = scenario

    def get_action(self, t):
        if not self.scenario:
            return Action(meal=0)
        else:
            times, actions = tuple(zip(*self.scenario))
            times2compare = [parseTime(time, self.start_time) for time in times]
            if t in times2compare:
                idx = times2compare.index(t)
                return Action(meal=actions[idx])
            return Action(meal=0)

    def reset(self):
        pass


class CustomScenarioWithDisturbance(CustomScenario):
    """
    Custom meal scenario + time-windowed disturbance modifiers.

    disturbance_windows: list of dict entries, each like:
      {
        "start_h": 6.0,
        "end_h": 12.0,
        "mods": {"kp1_mult": 1.2, "p2u_mult": 0.85}
      }
    Time is in hours since start_time.
    """

    def __init__(self, start_time, scenario, disturbance_windows=None):
        super().__init__(start_time=start_time, scenario=scenario)
        self.disturbance_windows = disturbance_windows or []

    def get_modifiers(self, t):
        if not self.disturbance_windows:
            return {}
        dt_h = (t - self.start_time).total_seconds() / 3600.0
        merged = {}
        for w in self.disturbance_windows:
            start_h = float(w.get("start_h", 0.0))
            end_h = float(w.get("end_h", 0.0))
            if start_h <= dt_h < end_h:
                mods = dict(w.get("mods", {}))
                # Merge rule: last window wins for direct-set keys; multipliers/adds
                # overwrite as well (keeps it simple/deterministic).
                merged.update(mods)
        return merged


def parseTime(time, start_time):
    if isinstance(time, (int, float)):
        t = start_time + timedelta(minutes=round(time * 60.0))
    elif isinstance(time, timedelta):
        t_sec = time.total_seconds()
        t_min = round(t_sec / 60.0)
        t = start_time + timedelta(minutes=t_min)
    elif isinstance(time, datetime):
        t = time
    else:
        raise ValueError('Expect time to be int, float, timedelta, datetime')
    return t
