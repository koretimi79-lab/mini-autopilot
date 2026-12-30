import os

os.environ["SDL_VIDEODRIVER"] = "dummy"  # no window needed

import numpy as np
import pytest

from autopilot.display import Display
from autopilot.perception import MODEL_PATH
from drive import Demo

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="no trained model yet")


def test_every_key_works_and_the_window_draws():
    demo, display = Demo(2001, "day"), Display()
    for key in ["b", "l", "b", "b", "p", "w", "w", "space", "space", "l", "n", "q"]:
        demo.press(key)
        demo.draw(display, *demo.update())
    assert demo.road_seed == 2002
    assert demo.weather == "dusk"


def test_autopilot_drives_and_the_keys_take_over():
    demo = Demo(2001, "day")
    for _ in range(40):
        _, _, command = demo.update(steer_key=1)
    assert abs(demo.world.lane_offset()) < 0.6  # the arrow keys are ignored on autopilot
    demo.press("space")
    _, _, command = demo.update(steer_key=1, pedal_key=-1)
    assert command.mode == "MANUAL"
    assert command.steer > 0 > command.accel


def test_leaving_the_road_starts_again():
    demo = Demo(2001, "day")
    demo.press("space")
    demo.world.car.x += 30 * np.cos(demo.world.car.heading + np.pi / 2)
    demo.world.car.y += 30 * np.sin(demo.world.car.heading + np.pi / 2)
    demo.update()
    assert demo.message == "Left the road"
    assert abs(demo.world.lane_offset()) < 0.1
