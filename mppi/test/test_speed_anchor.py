#!/usr/bin/env python3
"""Tests for NODE_SPEED_ANCHOR 'previous' (mppi_node.anchored_speed_command), added 2026-12-05.

    source /opt/ros/jazzy/setup.bash && python3 mppi/test/test_speed_anchor.py

The closed-loop test uses the car's speed loop fitted on run 2026-12-05_12-24-14 (a = 11.5 (v_cmd - v), held-out
error 4.1 cm/s at 0.5 s) and the node's timing on the car (command published 80 ms into an 87 ms cycle; the 1A speed
reads +0.054 m/s high while braking). With those, the original rule reproduces the car's measured braking shortfall
(-0.45 simulated vs -0.47 m/s^2 measured for -1.5 planned)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
from mppi_node import (ANCHOR_MAX_GAP_S, ANCHOR_MIN_SPEED, NODE_DEFAULTS, SPEED_ANCHORS,  # noqa: E402
                       anchored_speed_command)

DT, GUARD, VMIN, VMAX = 0.1, 0.8, 0.0, 3.0
K_CAR, PERIOD, CALLBACK, BIAS = 11.5, 0.087, 0.080, 0.054


def cmd(prev, prev_t, now, v, a, teleop_t=None, guard=GUARD, vmax=VMAX):
    return anchored_speed_command(prev, prev_t, now, v, a, DT, guard, VMIN, vmax, teleop_t)


def closed_loop(rule, a_plan, bias, T=3.0, h=0.001):
    """Realised acceleration (0.3-0.9 s) of the fitted car under a constant planned acceleration."""
    v = 3.0 if a_plan < 0 else 1.0
    vcmd, prev, prev_t, t, next_cb, pending, vs = v, None, None, 0.0, 0.0, None, []
    while t < T:
        if t >= next_cb:                                  # callback starts: reads the (biased) speed
            v_meas = v + bias
            publish_t = t + CALLBACK
            if rule == 'measured':
                new = min(max(v_meas + a_plan * DT, VMIN), 10.0)
            else:
                new, _ = anchored_speed_command(prev, prev_t, publish_t, v_meas, a_plan, DT, GUARD, VMIN, 10.0)
                prev, prev_t = new, publish_t
            pending = (publish_t, new)
            next_cb += PERIOD
        if pending and t >= pending[0]:
            vcmd, pending = pending[1], None
        v += K_CAR * (vcmd - v) * h
        t += h
        vs.append(v)
    vs = np.array(vs)
    return (vs[int(0.9 / h)] - vs[int(0.3 / h)]) / 0.6


class TestAnchoredSpeedCommand(unittest.TestCase):
    def test_default_is_original(self):
        self.assertEqual(NODE_DEFAULTS['NODE_SPEED_ANCHOR'], 'measured')
        self.assertIn('previous', SPEED_ANCHORS)

    def test_chains_on_previous_command(self):
        v, chained = cmd(3.0, 10.0, 10.087, 3.05, -1.5)
        self.assertTrue(chained)
        self.assertAlmostEqual(v, 3.0 - 1.5 * 0.087, places=9)

    def test_first_command_uses_measured_rule(self):
        v, chained = cmd(None, None, 10.0, 2.0, 1.0)
        self.assertFalse(chained)
        self.assertAlmostEqual(v, 2.0 + 1.0 * DT, places=9)

    def test_stale_previous_reanchors(self):
        v, chained = cmd(1.0, 10.0, 10.0 + ANCHOR_MAX_GAP_S + 0.01, 2.0, 0.0)
        self.assertFalse(chained)
        self.assertAlmostEqual(v, 2.0, places=9)

    def test_teleop_reanchors(self):
        v, chained = cmd(1.0, 10.0, 10.09, 2.0, 0.0, teleop_t=10.05)
        self.assertFalse(chained)
        self.assertAlmostEqual(v, 2.0, places=9)
        v, chained = cmd(2.0, 10.0, 10.09, 2.0, 0.0, teleop_t=10.09 - ANCHOR_MAX_GAP_S - 0.01)  # old teleop
        self.assertTrue(chained)

    def test_low_speed_reanchors(self):
        v, chained = cmd(1.0, 10.0, 10.09, ANCHOR_MIN_SPEED - 0.05, 1.0)
        self.assertFalse(chained)

    def test_guard(self):
        v, _ = cmd(1.0, 10.0, 10.09, 3.0, 0.0)              # previous far below the real speed
        self.assertAlmostEqual(v, 3.0 - GUARD, places=9)
        v, _ = cmd(2.9, 10.0, 10.09, 1.5, 0.0)              # previous far above
        self.assertAlmostEqual(v, 1.5 + GUARD, places=9)

    def test_speed_limits(self):
        v, _ = cmd(3.0, 10.0, 10.09, 2.95, 3.0)
        self.assertEqual(v, VMAX)
        v, _ = cmd(0.4, 10.0, 10.09, 0.35, -3.0)
        self.assertGreaterEqual(v, VMIN)

    def test_closed_loop_realises_planned_acceleration(self):
        for a in (-3.0, -1.5, -0.5, 1.5, 3.0):
            bias = BIAS if a < 0 else 0.0
            got = closed_loop('previous', a, bias)
            self.assertAlmostEqual(got, a, delta=0.08 * abs(a) + 0.02, msg=f'planned {a}, realised {got:.3f}')

    def test_closed_loop_original_rule_reproduces_car(self):
        got = closed_loop('measured', -1.5, BIAS)
        self.assertAlmostEqual(got, -0.47, delta=0.08)      # measured on the car: -0.47 m/s^2


if __name__ == '__main__':
    unittest.main(verbosity=2)
