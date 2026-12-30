"""Decides how to steer, accelerate and brake from what the vision network reports."""

from dataclasses import dataclass

import numpy as np

from autopilot.perception import PATH_DISTANCES
from autopilot.world import DT, MAX_BRAKE, WHEELBASE

SPEED_LIMIT = 15.0  # m/s, about 34 mph
COMFORT_ACCEL = 2.0
COMFORT_BRAKE = 4.0
CORNER_GRIP = 2.5  # sideways acceleration we allow in bends, m/s^2
STANDSTILL_GAP = 4.0  # meters left to a stopped car
TIME_GAP = 1.5  # seconds kept behind a moving car


@dataclass
class Command:
    steer: float
    accel: float
    mode: str  # CRUISE, CURVE, FOLLOW or BRAKE


class LeadTracker:
    """Smooths the noisy gap readings and works out how fast the car in front is going.

    This is an alpha-beta filter: predict the next gap, compare it with the new reading, then
    move the gap and the speed part of the way towards what the reading suggests.
    """

    ALPHA, BETA = 0.25, 0.03
    FRAMES_TO_TRUST = 3  # a car must be seen this many times in a row
    FRAMES_TO_FORGET = 8

    def __init__(self):
        self.seen = 0
        self.missed = 0
        self.gap = None
        self.lead_speed = 0.0

    def update(self, perception, speed):
        if perception.lead_probability > 0.5:
            self.missed = 0
            self.seen += 1
            if self.gap is None:
                self.gap, self.lead_speed = perception.lead_gap, speed
        else:
            self.missed += 1
            if self.missed >= self.FRAMES_TO_FORGET or self.seen < self.FRAMES_TO_TRUST:
                self.seen, self.gap = 0, None
        if self.gap is None:
            return

        self.gap += (self.lead_speed - speed) * DT
        if self.missed == 0:
            error = perception.lead_gap - self.gap
            self.gap += self.ALPHA * error
            self.lead_speed = max(0.0, self.lead_speed + self.BETA / DT * error)
        self.gap = max(self.gap, 0.1)

    @property
    def tracking(self):
        return self.gap is not None and self.seen >= self.FRAMES_TO_TRUST


class Autopilot:
    def __init__(self, speed_limit=SPEED_LIMIT):
        self.speed_limit = speed_limit
        self.tracker = LeadTracker()

    def drive(self, perception, speed):
        self.tracker.update(perception, speed)
        accel, mode = self._speed_control(perception.path, speed)
        return Command(steer_along(perception.path, speed), accel, mode)

    def _speed_control(self, path, speed):
        target = min(self.speed_limit, curve_speed(path))
        free_road = 1 - (speed / target) ** 4
        mode = "CURVE" if target < self.speed_limit - 0.5 else "CRUISE"
        if not self.tracker.tracking:
            return _comfortable(COMFORT_ACCEL * free_road), mode

        gap, closing = self.tracker.gap, speed - self.tracker.lead_speed

        # Emergency: would stopping in time take more than comfortable braking?
        if closing > 0 and closing**2 / (2 * max(gap - 2, 0.1)) > COMFORT_BRAKE:
            return -MAX_BRAKE, "BRAKE"

        # Intelligent Driver Model: ease off as the gap shrinks towards the one we want.
        wanted = STANDSTILL_GAP + max(
            0, speed * TIME_GAP + speed * closing / (2 * np.sqrt(COMFORT_ACCEL * COMFORT_BRAKE))
        )
        crowding = (wanted / gap) ** 2
        if crowding > 0.25:
            mode = "FOLLOW"
        return _comfortable(COMFORT_ACCEL * (free_road - crowding)), mode


def steer_along(path, speed):
    """Pure pursuit: the steering angle whose arc passes through a point on the path."""
    look_ahead = np.clip(2 + 0.4 * speed, 5, 16)
    x = np.interp(look_ahead, PATH_DISTANCES, path[:, 0])
    y = np.interp(look_ahead, PATH_DISTANCES, path[:, 1])
    return float(np.arctan(2 * WHEELBASE * y / (x**2 + y**2)))


def curve_speed(path):
    """The fastest speed now that still lets us slow down in time for the bends ahead."""
    step = np.diff(path, axis=0)
    heading = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    middle = (PATH_DISTANCES[1:] + PATH_DISTANCES[:-1]) / 2
    # Measured across two gaps at a time to calm the noise.
    curvature = np.abs(heading[2:] - heading[:-2]) / (middle[2:] - middle[:-2])
    in_bend = CORNER_GRIP / np.maximum(curvature, 1e-4)
    return float(np.sqrt((in_bend + 2 * COMFORT_ACCEL * middle[:-2]).min()))


def _comfortable(accel):
    return float(np.clip(accel, -COMFORT_BRAKE, COMFORT_ACCEL))
