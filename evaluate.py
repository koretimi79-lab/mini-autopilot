"""Drive the finished autopilot on roads it has never seen and write down how it did.

python evaluate.py                     # the final test roads
python evaluate.py --roads validation  # the roads used while building it
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from autopilot.perception import Vision
from autopilot.scenarios import SCENARIOS, drive

ROADS = {"validation": range(1000, 1010), "test": range(2000, 2020)}
WEATHERS = ("day", "overcast", "dusk")
REPORTS = Path("reports")

# name: (model file or None for the right answers, weathers, scenarios)
SYSTEMS = {
    "right_answers": (None, WEATHERS, SCENARIOS),
    "vision": ("models/vision.pt", WEATHERS, SCENARIOS),
    "vision_centered": ("models/vision_centered.pt", WEATHERS, ("open_road", "off_center")),
    "vision_in_fog": ("models/vision.pt", ("fog",), ("open_road", "sudden_stop")),
    "vision_at_night": ("models/vision.pt", ("night",), ("open_road", "sudden_stop")),
}


def run_one(job):
    system, seed, scenario, weather, model = job
    torch.set_num_threads(1)
    return system, drive(seed, scenario, weather, Vision(model) if model else None)


def summarize(results):
    meters = sum(r.meters for r in results)
    return {
        "drives": len(results),
        "km": round(meters / 1000, 2),
        "crashes": sum(r.crashed for r in results),
        "left_road": sum(r.left_road for r in results),
        "left_lane": sum(r.left_lane for r in results),
        "mean_offset_cm": round(100 * sum(r.mean_offset * r.meters for r in results) / meters, 1),
        "worst_offset_cm": round(100 * max(r.worst_offset for r in results), 1),
        "smallest_gap_m": min(r.smallest_gap for r in results),
        "drives_with_emergency_brake": sum(r.emergency_brakes > 0 for r in results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roads", choices=ROADS, default="test")
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    args = parser.parse_args()

    jobs = []
    for system in args.systems:
        model, weathers, scenarios = SYSTEMS[system]
        for i, seed in enumerate(ROADS[args.roads]):
            for scenario in scenarios:
                jobs.append((system, seed, scenario, weathers[i % len(weathers)], model))
    with ProcessPoolExecutor() as pool:
        finished = list(pool.map(run_one, jobs))

    summary = {}
    for system in args.systems:
        mine = [result for name, result in finished if name == system]
        summary[system] = {}
        for scenario in SYSTEMS[system][2]:
            scores = summarize([r for r in mine if r.scenario == scenario])
            summary[system][scenario] = scores
            print(f"{system:16} {scenario:12}", *(f"{k}={v}" for k, v in scores.items()))

    # Infinity (no car ahead) is not valid JSON, so it is written as null.
    text = json.dumps(summary, indent=2).replace("Infinity", "null")
    (REPORTS / f"driving_{args.roads}.json").write_text(text + "\n")
    with open(REPORTS / f"driving_{args.roads}.csv", "w", newline="") as file:
        rows = [{"system": system, **asdict(result)} for system, result in finished]
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
