"""Grade the network on its own, one picture at a time, in every kind of weather.

python evaluate_vision.py
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from autopilot.camera import WEATHER, RoadMap
from autopilot.perception import Vision, network_image, true_perception
from autopilot.road import Road
from evaluate import ROADS
from make_data import random_scene

SCENES_PER_ROAD = 60


def grade_road(seed):
    """Every scene is drawn once in each weather, so the scores can be compared fairly."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    road, vision = Road(seed), Vision()
    road_map = RoadMap(road)
    rows = []
    for _ in range(SCENES_PER_ROAD):
        world = random_scene(rng, road, centered=False)
        truth = true_perception(world)
        for name, weather in WEATHER.items():
            seen = vision.look(network_image(world, road_map, weather))
            miss = np.linalg.norm(seen.path - truth.path, axis=1)
            present, noticed = truth.lead_probability > 0.5, seen.lead_probability > 0.5
            gap_error = (seen.lead_gap / truth.lead_gap - 1) if present else np.nan
            rows.append((name, miss[2], miss[7], present, noticed, gap_error))
    return rows


def main():
    with ProcessPoolExecutor() as pool:
        rows = [row for road in pool.map(grade_road, ROADS["test"]) for row in road]
    report = {}
    for name in WEATHER:
        near, far, present, noticed, gap_error = np.array([r[1:] for r in rows if r[0] == name]).T
        there = present == 1
        report[name] = {
            "pictures": len(near),
            "path_error_at_12m_cm": round(100 * near.mean(), 1),
            "path_error_at_35m_cm": round(100 * far.mean(), 1),
            "cars_noticed_percent": round(100 * noticed[there].mean(), 1),
            "false_sightings_percent": round(100 * noticed[~there].mean(), 1),
            "gap_error_percent": round(100 * np.abs(gap_error[there]).mean(), 1),
        }
        print(f"{name:9}", *(f"{key}={value}" for key, value in report[name].items()))
    Path("reports/vision_test.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
