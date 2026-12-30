"""Turning a camera image into what the controller needs: the path ahead and the car in front."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from autopilot.camera import FIELD_OF_VIEW, Camera
from autopilot.road import RIGHT_LANE

IMAGE_WIDTH, IMAGE_HEIGHT = 160, 80
PATH_DISTANCES = np.array([4, 8, 12, 16, 20, 25, 30, 35], dtype=np.float32)  # meters ahead
LEAD_RANGE = 45.0  # cars farther away than this are ignored
MODEL_PATH = Path(__file__).parent.parent / "models" / "vision.pt"


@dataclass
class Perception:
    path: np.ndarray  # (8, 2): lane center points as (meters ahead, meters left)
    lead_probability: float  # is there a car ahead in our lane?
    lead_gap: float  # bumper-to-bumper meters, only meaningful if there is one


def true_perception(world):
    """The right answer, read straight from the simulator. Used for training and grading."""
    s, _ = world.road.to_road(world.car.x, world.car.y)
    x, y, _ = world.road.to_world(s + PATH_DISTANCES, RIGHT_LANE)
    path = np.stack(world.to_car_frame(x, y), axis=1).astype(np.float32)

    lead, gap = world.lead_car()
    seen = False
    if lead is not None and gap < LEAD_RANGE:
        x, y, _ = world.road.to_world(lead.s, lead.lane)
        ahead, left = world.to_car_frame(x, y)
        seen = ahead > 0 and abs(left) < ahead * np.tan(FIELD_OF_VIEW / 2)
    return Perception(path, float(seen), float(max(gap, 0.5)) if seen else LEAD_RANGE)


class VisionNet(nn.Module):
    """One shared image encoder with two heads: the path, and the car in front."""

    def __init__(self):
        super().__init__()

        def block(inputs, outputs):
            return nn.Sequential(
                nn.Conv2d(inputs, outputs, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(outputs),
                nn.ReLU(),
            )

        self.encoder = nn.Sequential(
            block(3, 24),
            block(24, 48),
            block(48, 64),
            block(64, 96),
            nn.Flatten(),
            nn.Linear(96 * 5 * 10, 128),
            nn.ReLU(),
        )
        self.path_head = nn.Linear(128, len(PATH_DISTANCES) * 2)
        self.lead_head = nn.Linear(128, 2)

    def forward(self, images):
        """images: (batch, 3, 80, 160) from 0 to 1. Returns path, lead logit, log of the gap.

        The path is how far each point is from "straight ahead", divided by its distance. That
        puts near and far points on the same scale.
        """
        features = self.encoder(images * 2 - 1)
        lead = self.lead_head(features)
        return self.path_head(features).view(-1, len(PATH_DISTANCES), 2), lead[:, 0], lead[:, 1]


def encode_path(path):
    straight = np.stack([PATH_DISTANCES, np.zeros_like(PATH_DISTANCES)], axis=1)
    return (path - straight) / PATH_DISTANCES[:, None]


def decode_path(encoded):
    straight = np.stack([PATH_DISTANCES, np.zeros_like(PATH_DISTANCES)], axis=1)
    return encoded * PATH_DISTANCES[:, None] + straight


# Drawn at twice the size and averaged down, so small distant things fade instead of flicker.
_camera = Camera(IMAGE_WIDTH * 2, IMAGE_HEIGHT * 2)


def network_image(world, road_map, weather):
    """The (80, 160, 3) image that the network sees."""
    big = _camera.render(world, road_map, weather)
    small = big.reshape(IMAGE_HEIGHT, 2, IMAGE_WIDTH, 2, 3).mean(axis=(1, 3))
    return small.astype(np.uint8)


class Vision:
    """The trained network, ready to look at one image at a time."""

    def __init__(self, model_path=MODEL_PATH):
        self.net = VisionNet()
        self.net.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        self.net.eval()

    @torch.inference_mode()
    def look(self, image):
        batch = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255
        path, logit, log_gap = self.net(batch)
        return Perception(
            path=decode_path(path[0].numpy()),
            lead_probability=float(torch.sigmoid(logit[0])),
            lead_gap=float(torch.exp(log_gap[0])),
        )
