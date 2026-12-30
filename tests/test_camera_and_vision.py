import numpy as np
import pytest
import torch

from autopilot.camera import WEATHER, Camera, RoadMap
from autopilot.perception import (
    MODEL_PATH,
    Vision,
    VisionNet,
    decode_path,
    encode_path,
    network_image,
    true_perception,
)
from autopilot.road import LEFT_LANE, RIGHT_LANE, Road
from autopilot.world import TrafficCar, World


@pytest.fixture(scope="module")
def road():
    return Road(1000)


@pytest.fixture(scope="module")
def road_map(road):
    return RoadMap(road)


def test_map_measures_distance_from_the_center_line(road, road_map):
    s = np.arange(5, road.length - 5, 7.3)
    for d in (-3.6, 0.0, 1.8):
        x, y, _ = road.to_world(s, np.full_like(s, d))
        found_s, found_d = road_map.look_up(x, y)
        assert np.abs(found_d - d).max() < 0.1
        assert np.abs(found_s - s).max() < 0.5


def test_things_farther_away_look_smaller_and_nearer_the_horizon():
    camera = Camera(320, 160)
    near_left, near_row = camera.project(10, 1, 0)
    far_left, far_row = camera.project(40, 1, 0)
    assert near_left < far_left < 160
    assert near_row > far_row > camera.horizon


def test_a_car_ahead_changes_the_picture(road, road_map):
    world = World.start(road, s=50)
    empty = network_image(world, road_map, WEATHER["day"])
    world.traffic.append(TrafficCar(65, RIGHT_LANE, 0, 0))
    assert empty.shape == (80, 160, 3)
    assert np.abs(network_image(world, road_map, WEATHER["day"]).astype(int) - empty).max() > 50


def test_true_path_starts_straight_ahead_and_shows_drift(road):
    centered = true_perception(World.start(road, s=50)).path
    drifted = true_perception(World.start(road, s=50, offset=1.0)).path
    assert centered[0] == pytest.approx([4, 0], abs=0.4)
    assert drifted[0, 1] - centered[0, 1] == pytest.approx(-1.0, abs=0.05)


def test_oncoming_cars_are_not_reported_as_lead_cars(road):
    world = World.start(road, s=50)
    world.traffic = [TrafficCar(65, LEFT_LANE, 0, 0)]
    assert true_perception(world).lead_probability == 0


def test_path_encoding_can_be_undone():
    path = np.random.default_rng(0).normal(0, 5, (8, 2)).astype(np.float32)
    assert decode_path(encode_path(path)) == pytest.approx(path, abs=1e-4)


def test_network_output_shapes():
    path, logit, log_gap = VisionNet()(torch.rand(2, 3, 80, 160))
    assert path.shape == (2, 8, 2)
    assert logit.shape == log_gap.shape == (2,)


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="no trained model yet")
def test_trained_network_sees_the_path_and_the_car(road, road_map):
    vision = Vision()
    for s in (50, 200, 350):
        world = World.start(road, s=s, offset=0.5)
        world.traffic = [TrafficCar(s + 20, RIGHT_LANE, 0, 0)]
        truth = true_perception(world)
        seen = vision.look(network_image(world, road_map, WEATHER["day"]))
        assert np.abs(seen.path[:3] - truth.path[:3]).max() < 0.6
        assert seen.lead_probability > 0.5
        assert seen.lead_gap == pytest.approx(truth.lead_gap, rel=0.3)
