"""Watch the autopilot drive, or take the wheel yourself.

python drive.py
python drive.py --road 2005 --weather dusk
python drive.py --record demo.mp4     # save a one-minute tour instead (needs ffmpeg)
"""

import argparse
import os
import subprocess
import time

import numpy as np

from autopilot.camera import WEATHER, RoadMap
from autopilot.control import Autopilot, Command
from autopilot.perception import Vision, network_image
from autopilot.road import LEFT_LANE, RIGHT_LANE, Road
from autopilot.world import CAR_LENGTH, DT, MAX_STEER, TrafficCar, World

LEAD_SPEED = 9.0
# The recorded tour: (seconds, key to press).
TOUR = [(4, "p"), (10, "b"), (17, "l"), (22, "l"), (32, "b"), (39, "b")]
TOUR += [(43, "w"), (46, "w"), (51, "w"), (54, "w")]
TOUR_SECONDS = 60


class Demo:
    def __init__(self, road_seed, weather):
        self.vision = Vision()
        self.weather = weather
        self.autopilot_on = True
        self.message, self.message_until = None, 0
        self.load_road(road_seed)

    def load_road(self, seed):
        self.road_seed = seed
        self.road = Road(seed)
        self.road_map = RoadMap(self.road)
        self.restart()

    def restart(self):
        self.world = World.start(self.road, speed=8.0)
        self.autopilot = Autopilot()
        self.lead = None
        for i in range(4):
            spot = (i + 0.5) * self.road.length / 4
            self.world.traffic.append(TrafficCar(spot, LEFT_LANE, 10, 10, (40, 80, 160)))
        self.clock = 0.0

    def press(self, key):
        if key == "space":
            self.autopilot_on = not self.autopilot_on
        elif key == "l":
            if self.lead:
                self.remove_lead()
            else:
                self.add_lead(gap=40, speed=LEAD_SPEED)
        elif key == "p":
            self.remove_lead()
            self.add_lead(gap=20, speed=0.0)
        elif key == "b" and self.lead:
            self.lead.target_speed = 0.0 if self.lead.target_speed else LEAD_SPEED
        elif key == "w":
            names = list(WEATHER)
            self.weather = names[(names.index(self.weather) + 1) % len(names)]
        elif key == "n":
            self.load_road(self.road_seed + 1)

    def remove_lead(self):
        if self.lead:
            self.world.traffic.remove(self.lead)
            self.lead = None

    def add_lead(self, gap, speed):
        s, _ = self.road.to_road(self.world.car.x, self.world.car.y)
        spot = (s + gap + CAR_LENGTH) % self.road.length
        self.lead = TrafficCar(spot, RIGHT_LANE, speed, speed)
        self.world.traffic.append(self.lead)

    def update(self, steer_key=0, pedal_key=0):
        """Move everything on by one step. Returns what was seen and decided."""
        seen = network_image(self.world, self.road_map, WEATHER[self.weather])
        perception = self.vision.look(seen)
        car = self.world.car
        command = self.autopilot.drive(perception, car.speed)
        if not self.autopilot_on:
            # Steering gets gentler with speed, or the keys would be impossible to use.
            steer = steer_key * MAX_STEER / (1 + car.speed / 4)
            pedal = {1: 2.5, 0: -0.5, -1: -6.0}[pedal_key]
            command = Command(steer, pedal, "MANUAL")
        self.world.step(command.steer, command.accel)
        self.clock += DT

        if self.world.crashed() or abs(self.world.lane_offset()) > 6:
            self.message = "Crashed" if self.world.crashed() else "Left the road"
            self.restart()
            self.message_until = 2.0
        elif self.clock > self.message_until:
            self.message = None
        return seen, perception, command

    def draw(self, display, seen, perception, command):
        display.draw(
            self.world,
            self.road_map,
            self.weather,
            seen,
            perception,
            command,
            self.autopilot.tracker,
            self.message,
        )


def play(demo):
    import pygame

    from autopilot.display import Display

    display = Display()
    due, skipped = time.perf_counter(), 0
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return
                demo.press(pygame.key.name(event.key))
        keys = pygame.key.get_pressed()
        steer = keys[pygame.K_LEFT] - keys[pygame.K_RIGHT]
        pedal = keys[pygame.K_UP] - keys[pygame.K_DOWN]
        decided = demo.update(steer, pedal)

        # Driving always runs at full speed. A slow computer just draws fewer frames.
        due += DT
        late = time.perf_counter() - due
        if late < 0 or skipped == 3:
            demo.draw(display, *decided)
            pygame.display.flip()
            skipped = 0
        else:
            skipped += 1
        if late > 0.5:  # far behind, for example after the window was dragged
            due = time.perf_counter()
        time.sleep(max(0, due - time.perf_counter()))


def record(demo, path):
    os.environ["SDL_VIDEODRIVER"] = "dummy"  # draw without opening a window
    import pygame

    from autopilot.display import SIZE, Display

    display = Display()
    command = f"ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {SIZE[0]}x{SIZE[1]}"
    command += f" -r {round(1 / DT)} -i - -c:v libx264 -pix_fmt yuv420p -crf 25"
    encoder = subprocess.Popen([*command.split(), path], stdin=subprocess.PIPE)
    tour = list(TOUR)
    for frame in range(int(TOUR_SECONDS / DT)):
        while tour and frame * DT >= tour[0][0]:
            demo.press(tour.pop(0)[1])
        demo.draw(display, *demo.update())
        pixels = pygame.surfarray.array3d(display.screen).swapaxes(0, 1)
        encoder.stdin.write(np.ascontiguousarray(pixels).tobytes())
    encoder.stdin.close()
    encoder.wait()
    print(f"Saved {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--road", type=int, default=2000, help="any number makes a road")
    parser.add_argument("--weather", choices=WEATHER, default="day")
    parser.add_argument("--record", metavar="FILE")
    args = parser.parse_args()
    demo = Demo(args.road, args.weather)
    if args.record:
        record(demo, args.record)
    else:
        play(demo)
