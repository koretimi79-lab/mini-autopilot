import numpy as np
import pytest

from autopilot.control import Autopilot, LeadTracker, curve_speed, steer_along
from autopilot.perception import PATH_DISTANCES, Perception
from autopilot.scenarios import SCENARIOS, drive
from autopilot.world import DT, MAX_BRAKE


def arc(radius):
    """A path that bends left with the given radius."""
    angle = PATH_DISTANCES / radius
    return np.stack([radius * np.sin(angle), radius * (1 - np.cos(angle))], axis=1)


STRAIGHT = arc(1e6)


def test_steers_towards_the_path():
    assert steer_along(STRAIGHT, 10) == pytest.approx(0, abs=1e-3)
    assert steer_along(arc(30), 10) > 0
    assert steer_along(arc(-30), 10) < 0


def test_steering_matches_the_bend():
    # At 15 m/s the car aims at the point exactly 8 m along the path.
    assert np.tan(steer_along(arc(30), 15)) == pytest.approx(2.8 / 30, rel=0.02)


def test_slows_down_for_tighter_bends():
    assert curve_speed(arc(20)) < curve_speed(arc(60)) < curve_speed(STRAIGHT)


def test_tracker_learns_the_speed_of_the_car_ahead():
    rng = np.random.default_rng(0)
    tracker, gap, guesses = LeadTracker(), 40.0, []
    for _ in range(300):
        gap += (6 - 8) * DT
        tracker.update(Perception(STRAIGHT, 1.0, gap * rng.normal(1, 0.05)), speed=8.0)
        guesses.append(tracker.lead_speed)
    assert np.mean(guesses[100:]) == pytest.approx(6, abs=0.5)
    assert tracker.gap == pytest.approx(gap, rel=0.1)


def test_one_false_sighting_does_not_brake():
    autopilot = Autopilot()
    clear = Perception(STRAIGHT, 0.0, 45)
    ghost = Perception(STRAIGHT, 0.99, 3)
    for perception in (clear, clear, ghost, clear):
        assert autopilot.drive(perception, 12.0).accel > 0


def test_emergency_brake_when_a_stopped_car_is_close():
    autopilot = Autopilot()
    speed, gap = 14.0, 20.0
    for _ in range(12):
        command = autopilot.drive(Perception(STRAIGHT, 1.0, gap), speed)
        gap -= speed * DT
    assert command.mode == "BRAKE"
    assert command.accel == -MAX_BRAKE


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_controller_is_safe_when_it_is_given_the_right_answers(scenario):
    result = drive(1003, scenario, "day")
    assert not result.crashed
    assert not result.left_road
    if scenario != "off_center":  # that one starts on the line
        assert not result.left_lane
    assert result.meters > 100
