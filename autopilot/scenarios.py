"""The driving tests: what the other cars do in each one, and how a drive is graded."""

from dataclasses import dataclass

import numpy as np

from autopilot.camera import WEATHER, RoadMap
from autopilot.control import Autopilot
from autopilot.perception import network_image, true_perception
from autopilot.road import LEFT_LANE, RIGHT_LANE, Road
from autopilot.world import CAR_LENGTH, CAR_WIDTH, DT, TrafficCar, World

SCENARIOS = ("open_road", "follow", "sudden_stop", "parked_car", "pull_out", "off_center")
DRIVE_SECONDS = 40
PULL_OUT_TIME = 8  # when a car blocks the lane with only PULL_OUT_GAP meters to spare
PULL_OUT_GAP = 20
OFF_CENTER_START = 1.0  # meters from the lane center, already on the line
# Past this offset a tire is on the lane marking.
LANE_LIMIT = (3.6 - CAR_WIDTH) / 2


def lead_target_speed(scenario, time, rng_speeds):
    """The speed the car in front is aiming for at this moment."""
    if scenario == "follow":
        return rng_speeds[int(time // 6) % len(rng_speeds)]
    if scenario == "sudden_stop":
        return 0.0 if 12 < time < 20 else 11.0
    raise ValueError(scenario)


def set_up(road, scenario, seed):
    """Our car at a random spot, oncoming traffic, and the car in front if there is one."""
    rng = np.random.default_rng(seed)
    start = rng.uniform(0, road.length)
    offset = OFF_CENTER_START * rng.choice([-1, 1]) if scenario == "off_center" else 0.0
    world = World.start(road, start, offset, speed=8.0)
    for i in range(5):
        speed = rng.uniform(7, 13)
        spot = (start + (i + 0.5) * road.length / 5) % road.length
        world.traffic.append(TrafficCar(spot, LEFT_LANE, speed, speed, (40, 80, 160)))
    if scenario not in ("open_road", "pull_out", "off_center"):
        gap, speed = (120, 0.0) if scenario == "parked_car" else (25, 8.0)
        add_lead(world, start, gap, speed)
    return world, rng.uniform(4, 13, size=8)


def add_lead(world, s, gap, speed):
    spot = (s + gap + CAR_LENGTH) % world.road.length
    world.traffic.append(TrafficCar(spot, RIGHT_LANE, speed, speed))


@dataclass
class Result:
    road: int
    scenario: str
    weather: str
    meters: float
    mean_offset: float  # average distance from the lane center
    worst_offset: float
    left_lane: bool  # a tire touched a lane marking
    left_road: bool  # the middle of the car crossed one, which ends the drive
    crashed: bool
    smallest_gap: float
    emergency_brakes: int  # how many separate times the brakes were slammed on


def drive(seed, scenario, weather, vision=None):
    """Drive one test. Without `vision`, the car is given the simulator's right answers."""
    road = Road(seed)
    road_map = RoadMap(road) if vision else None
    world, speeds = set_up(road, scenario, seed)
    autopilot = Autopilot()
    # On the open road the test is one full lap. Traffic tests last a fixed time.
    seconds = 180 if scenario == "open_road" else DRIVE_SECONDS

    offsets, meters, smallest_gap, brakes = [], 0.0, np.inf, 0
    was_braking = left_road = crashed = False
    while world.time < seconds and not (left_road or crashed):
        if scenario == "open_road" and meters > road.length:
            break
        if scenario in ("parked_car", "pull_out") and world.car.speed < 0.05:
            break  # stopped safely
        if scenario == "pull_out" and world.lead_car()[0] is None and world.time >= PULL_OUT_TIME:
            s, _ = road.to_road(world.car.x, world.car.y)
            add_lead(world, s, PULL_OUT_GAP, 0.0)
        if scenario in ("follow", "sudden_stop"):
            world.traffic[-1].target_speed = lead_target_speed(scenario, world.time, speeds)

        if vision:
            perception = vision.look(network_image(world, road_map, WEATHER[weather]))
        else:
            perception = true_perception(world)
        command = autopilot.drive(perception, world.car.speed)
        world.step(command.steer, command.accel)

        braking = command.mode == "BRAKE"
        brakes += braking and not was_braking
        was_braking = braking
        meters += world.car.speed * DT
        offsets.append(abs(world.lane_offset()))
        smallest_gap = min(smallest_gap, world.lead_car()[1])
        left_road, crashed = offsets[-1] > 1.8, world.crashed()

    return Result(
        road=seed,
        scenario=scenario,
        weather=weather,
        meters=round(meters, 1),
        mean_offset=round(float(np.mean(offsets)), 4),
        worst_offset=round(float(np.max(offsets)), 3),
        left_lane=bool(max(offsets) > LANE_LIMIT),
        left_road=bool(left_road),
        crashed=bool(crashed),
        smallest_gap=round(float(smallest_gap), 2),
        emergency_brakes=int(brakes),
    )
