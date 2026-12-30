"""Make the training images by placing the car at random spots on random roads.

    python make_data.py

Each image is saved with the right answers, which the simulator already knows.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from autopilot.camera import WEATHER, RoadMap
from autopilot.perception import encode_path, network_image, true_perception
from autopilot.road import LEFT_LANE, RIGHT_LANE, Road
from autopilot.world import CAR_LENGTH, TrafficCar, World

DATA = Path("data")
TRAIN_ROADS = range(0, 100)
VALIDATION_ROADS = range(1000, 1010)
# Fog and night are left out on purpose. They are the "never seen before" test.
TRAIN_WEATHER = ("day", "overcast", "dusk")
COLORS = [
    (178, 34, 34),
    (40, 80, 160),
    (225, 225, 225),
    (35, 35, 40),
    (150, 155, 160),
    (200, 150, 40),
]


def random_car(rng, s, lane):
    color = COLORS[rng.integers(len(COLORS))]
    return TrafficCar(s, lane, 0, 0, color, braking=bool(rng.random() < 0.4))


def random_scene(rng, road, centered):
    s = rng.uniform(0, road.length)
    # Off-center views teach the network how to get back when the car has drifted.
    offset = 0.0 if centered else rng.uniform(-1.5, 1.5)
    heading_error = 0.0 if centered else np.radians(rng.uniform(-12, 12))
    world = World.start(road, s, offset, heading_error)
    if rng.random() < 0.55:
        gap = np.exp(rng.uniform(np.log(1), np.log(60)))
        world.traffic.append(random_car(rng, (s + gap + CAR_LENGTH) % road.length, RIGHT_LANE))
    for _ in range(rng.integers(0, 4)):
        spot = (s + rng.uniform(3, 80)) % road.length
        world.traffic.append(random_car(rng, spot, LEFT_LANE))
    return world


def images_from_road(seed, count, centered):
    rng = np.random.default_rng(seed + 50_000)
    road = Road(seed)
    road_map = RoadMap(road)
    images, paths, leads = [], [], []
    for _ in range(count):
        world = random_scene(rng, road, centered)
        weather = WEATHER[TRAIN_WEATHER[rng.integers(len(TRAIN_WEATHER))]]
        truth = true_perception(world)
        images.append(network_image(world, road_map, weather))
        paths.append(encode_path(truth.path))
        leads.append((truth.lead_probability, truth.lead_gap))
    return np.array(images), np.array(paths, np.float32), np.array(leads, np.float32)


def build(name, seeds, per_road, centered=False):
    with ProcessPoolExecutor() as pool:
        jobs = [pool.submit(images_from_road, seed, per_road, centered) for seed in seeds]
        images, paths, leads = zip(*[job.result() for job in jobs], strict=True)
    DATA.mkdir(exist_ok=True)
    np.savez(
        DATA / f"{name}.npz",
        images=np.concatenate(images),
        paths=np.concatenate(paths),
        leads=np.concatenate(leads),
    )
    print(f"{name}: {len(seeds) * per_road:,} images from {len(seeds)} roads")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-road", type=int, default=300)
    args = parser.parse_args()
    build("train", TRAIN_ROADS, args.per_road)
    build("train_centered", TRAIN_ROADS, args.per_road, centered=True)
    build("validation", VALIDATION_ROADS, 300)
