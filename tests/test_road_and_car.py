import numpy as np
import pytest

from autopilot.road import LEFT_LANE, MIN_RADIUS, RIGHT_LANE, Road
from autopilot.world import CAR_LENGTH, DT, Car, TrafficCar, World


@pytest.fixture(scope="module")
def road():
    return Road(7)


def test_same_seed_gives_the_same_road(road):
    assert np.array_equal(road.points, Road(7).points)
    assert not np.array_equal(road.points[:50], Road(8).points[:50])


def test_no_bend_is_too_tight(road):
    assert np.abs(road.curvature).max() < 1 / MIN_RADIUS


@pytest.mark.parametrize("s, d", [(10, 0), (123.4, -1.8), (300, 3)])
def test_road_and_world_positions_agree(road, s, d):
    x, y, _ = road.to_world(s, d)
    assert road.to_road(x, y) == pytest.approx((s, d), abs=0.05)


def test_distance_ahead_works_across_the_start_line(road):
    assert road.distance_ahead(road.length - 5, 10) == pytest.approx(15)
    assert road.distance_ahead(10, road.length - 5) == pytest.approx(-15)


def test_car_drives_in_the_circle_its_steering_asks_for():
    steer, speed = 0.2, 5.0
    car = Car(0, 0, 0, speed=speed, steer=steer)
    radius = 2.8 / np.tan(steer)
    for _ in range(int(np.pi * radius / (speed * DT))):  # half a circle
        car.move(steer, 0)
    assert np.hypot(car.x, car.y) == pytest.approx(2 * radius, rel=0.02)


def test_brakes_stop_the_car_but_never_reverse_it():
    car = Car(0, 0, 0, speed=1.0)
    for _ in range(20):
        car.move(0, -8)
    assert car.speed == 0


def test_lead_car_ignores_the_other_lane_and_cars_behind(road):
    world = World.start(road, s=100)
    world.traffic = [
        TrafficCar(110, LEFT_LANE, 0, 0),
        TrafficCar(90, RIGHT_LANE, 0, 0),
        TrafficCar(130, RIGHT_LANE, 0, 0),
    ]
    lead, gap = world.lead_car()
    assert lead is world.traffic[2]
    assert gap == pytest.approx(30 - CAR_LENGTH, abs=0.1)
