"""Draws what a camera behind the windshield would see.

For the ground, each pixel's ray is followed until it hits the road plane, and that spot is
colored by its distance from the center line. Cars and trees are then painted on top as simple
shapes, farthest first.
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from autopilot.road import LANE_WIDTH
from autopilot.world import CAR_LENGTH, CAR_WIDTH

CAMERA_HEIGHT = 1.4
FIELD_OF_VIEW = np.radians(85)
HORIZON = 0.36  # how far down the image the horizon sits
VIEW_DISTANCE = 150.0
NEAR = 0.4  # nothing closer than this is drawn

MAP_CELL = 0.5  # meters per cell of the road map
MAP_REACH = 12.0  # the map covers this far either side of the center line
FAR_FROM_ROAD = 1000.0
TREE_COUNT = 140


@dataclass(frozen=True)
class Weather:
    sky: tuple
    light: float = 1.0
    tint: tuple = (1.0, 1.0, 1.0)
    fog: float = 0.0  # share of light lost per meter
    headlights: bool = False


WEATHER = {
    "day": Weather(sky=(135, 190, 235)),
    "overcast": Weather(sky=(180, 185, 190), light=0.8),
    "dusk": Weather(sky=(225, 140, 95), light=0.6, tint=(1.1, 0.92, 0.85)),
    "fog": Weather(sky=(196, 200, 204), light=0.85, fog=0.03),
    "night": Weather(sky=(12, 16, 32), light=0.12, headlights=True),
}


class RoadMap:
    """For every ground cell near the road: distance along it (s) and left of its center (d)."""

    def __init__(self, road):
        self.origin = road.points.min(axis=0) - MAP_REACH - 5
        size = road.points.max(axis=0) + MAP_REACH + 5 - self.origin
        self.shape = tuple((size / MAP_CELL).astype(int) + 2)

        # Walk outwards from every center line point and note which point each cell belongs to.
        # Going from the outside in lets the closest point have the last word.
        owner = np.full(self.shape, -1)
        for d in sorted(np.arange(-MAP_REACH, MAP_REACH, 0.25), key=abs, reverse=True):
            for nudge in (-0.3, 0.3, 0):  # fills the gaps on the outside of bends
                spots = road.points + d * road.normal + nudge * road.tangent
                cell = ((spots - self.origin) / MAP_CELL).round().astype(int)
                owner[cell[:, 0], cell[:, 1]] = np.arange(road.count)

        ix, iy = np.nonzero(owner >= 0)
        i = owner[ix, iy]
        offset = np.stack([ix, iy], axis=1) * MAP_CELL + self.origin - road.points[i]
        self.d = np.full(self.shape, FAR_FROM_ROAD, dtype=np.float32)
        self.s = np.zeros(self.shape, dtype=np.float32)
        self.d[ix, iy] = (offset * road.normal[i]).sum(axis=1)
        self.s[ix, iy] = i * road.step + (offset * road.tangent[i]).sum(axis=1)

        # Cells whose neighbours are all known too, so blending between them is safe.
        known = owner >= 0
        self.known = np.zeros(self.shape, dtype=bool)
        self.known[:-1, :-1] = known[:-1, :-1] & known[1:, :-1] & known[:-1, 1:] & known[1:, 1:]

        rng = np.random.default_rng(road.seed + 10_000)
        self.grain = rng.normal(0, 1, (256, 256)).astype(np.float32)
        self.trees = self._plant_trees(road, rng)

    def _plant_trees(self, road, rng):
        trees = []
        while len(trees) < TREE_COUNT:
            side = rng.choice([-1, 1]) * rng.uniform(7.5, 30)
            x, y, _ = road.to_world(rng.uniform(0, road.length), side)
            nearest = np.sqrt(((road.points - [x, y]) ** 2).sum(axis=1).min())
            if nearest > 7:
                trees.append((float(x), float(y), rng.uniform(4, 8), rng.uniform(0.75, 1.2)))
        return trees

    def look_up(self, x, y):
        """(s, d) at world points, blended between cells to keep the painted lines smooth."""
        fx = (x - float(self.origin[0])) / MAP_CELL
        fy = (y - float(self.origin[1])) / MAP_CELL
        ix = np.clip(fx.astype(np.int32), 0, self.shape[0] - 2)
        iy = np.clip(fy.astype(np.int32), 0, self.shape[1] - 2)
        px, py = np.clip(fx - ix, 0, 1, dtype=np.float32), np.clip(fy - iy, 0, 1, dtype=np.float32)
        row = self.shape[1]
        cell = ix * row + iy  # np.take on a flat index is much faster than grid[ix, iy]

        def blend(grid):
            near = grid.take(cell) * (1 - py) + grid.take(cell + 1) * py
            far = grid.take(cell + row) * (1 - py) + grid.take(cell + row + 1) * py
            return near * (1 - px) + far * px

        return blend(self.s), np.where(self.known.take(cell), blend(self.d), FAR_FROM_ROAD)

    def grain_at(self, x, y):
        """A fixed speckle that gives the ground some texture. Repeats every 64 meters."""
        across, along = (x * 4).astype(np.int32) & 255, (y * 4).astype(np.int32) & 255
        return self.grain.take(across * 256 + along)


class Camera:
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.focal = width / 2 / np.tan(FIELD_OF_VIEW / 2)
        self.horizon = height * HORIZON

        # Where each pixel below the horizon meets the ground: meters ahead and to the left.
        row, col = np.mgrid[0:height, 0:width] + 0.5
        below = np.maximum(row - self.horizon, 1e-6)
        ahead = self.focal * CAMERA_HEIGHT / below
        self.ground = (row > self.horizon) & (ahead < VIEW_DISTANCE)
        self.ahead = ahead[self.ground].astype(np.float32)
        self.left = self.ahead * ((width / 2 - col[self.ground]) / self.focal).astype(np.float32)
        self.pixel_size = self.ahead / self.focal  # meters of road one pixel covers

    def project(self, ahead, left, up):
        """Pixel (column, row) of a point given in meters from our car."""
        return (
            self.width / 2 - self.focal * left / ahead,
            self.horizon + self.focal * (CAMERA_HEIGHT - up) / ahead,
        )

    def render(self, world, road_map, weather):
        """The camera image as a (height, width, 3) array of bytes."""
        image = np.empty((self.height, self.width, 3), dtype=np.float32)
        image[:] = np.multiply(weather.sky, 1.0)
        image[self.ground] = self._ground(world, road_map, weather)
        picture = Image.fromarray(image.clip(0, 255).astype(np.uint8))
        self._draw_objects(ImageDraw.Draw(picture), world, road_map, weather)
        return np.asarray(picture)

    def _ground(self, world, road_map, weather):
        car = world.car
        cos, sin = np.float32(np.cos(car.heading)), np.float32(np.sin(car.heading))
        x = float(car.x) + self.ahead * cos - self.left * sin
        y = float(car.y) + self.ahead * sin + self.left * cos
        s, d = road_map.look_up(x, y)

        grain = road_map.grain_at(x, y)[:, None]
        color = np.array([82, 128, 62], np.float32) + 7 * grain

        # Only some of the ground is road, so only that part gets the detailed work.
        # The road is symmetric, so the distance from the center line covers both sides at once.
        road = np.flatnonzero(np.abs(d) < LANE_WIDTH + 2)
        s, side, pixel_size = s[road], np.abs(d[road]), self.pixel_size[road]

        def stripe(center, width):
            """How much of each pixel is covered by a stripe running along the road."""
            overlap = (width + pixel_size) / 2 - np.abs(side - center)
            most = np.minimum(1, width / pixel_size)
            return np.clip(overlap / pixel_size, 0, most)[:, None]

        asphalt = np.array([88, 90, 95], np.float32) + 3 * grain[road]
        white, yellow = np.float32(235), np.array([240, 200, 60], np.float32)
        surface = color[road]
        surface += stripe(0, 2 * LANE_WIDTH + 1.0) * (asphalt - surface)
        surface += stripe(LANE_WIDTH, 0.18) * (white - surface)
        surface += stripe(0, 0.18) * (s % 6 < 3)[:, None] * (yellow - surface)
        color[road] = surface
        return self._light(color, self.ahead[:, None], weather)

    def _light(self, color, distance, weather):
        """Apply the time of day and the fog to a color seen `distance` meters away."""
        light = weather.light
        if weather.headlights:
            light = light + 0.9 * np.exp(-distance / 14)
        clear = np.exp(-weather.fog * distance)
        lit = np.asarray(color) * light * np.array(weather.tint, np.float32)
        return lit * clear + np.array(weather.sky, np.float32) * (1 - clear)

    def _draw_objects(self, draw, world, road_map, weather):
        shapes = []
        for x, y, height, shade in road_map.trees:
            ahead, left = world.to_car_frame(x, y)
            if NEAR < ahead < 90 and abs(left) < ahead + 4:
                shapes.append((ahead, self._draw_tree, (ahead, left, height, shade)))
        for other in world.traffic:
            x, y, heading = world.road.to_world(other.s, other.lane)
            ahead, left = world.to_car_frame(x, y)
            if -CAR_LENGTH < ahead < 90:
                if other.oncoming:
                    heading = heading + np.pi
                turn = heading - world.car.heading
                shapes.append((ahead, self._draw_car, (other, ahead, left, turn)))
        for _, paint, details in sorted(shapes, key=lambda shape: -shape[0]):
            paint(draw, weather, *details)

    def _shape(self, draw, weather, corners, color, glow=False):
        """Paint a flat shape given by corners of (ahead, left, up)."""
        corners = _cut_at_near_plane(corners)
        if len(corners) < 3:
            return
        distance = np.mean([corner[0] for corner in corners])
        if not glow:
            color = self._light(color, distance, weather)
        pixels = [self.project(*corner) for corner in corners]
        draw.polygon(pixels, fill=tuple(int(c) for c in np.clip(color, 0, 255)))

    def _draw_tree(self, draw, weather, ahead, left, height, shade):
        trunk = [(-0.2, 0), (0.2, 0), (0.2, 0.4), (-0.2, 0.4)]
        crown = [(-0.32, 0.3), (0.32, 0.3), (0.22, 0.62), (0, 1.0), (-0.22, 0.62)]
        for outline, wide, color in (
            (trunk, 1.0, (92, 70, 50)),
            (crown, height, (44 * shade, 96 * shade, 46 * shade)),
        ):
            corners = [(ahead, left + side * wide, up * height) for side, up in outline]
            self._shape(draw, weather, corners, color)

    def _draw_car(self, draw, weather, other, ahead, left, turn):
        cos, sin = np.cos(turn), np.sin(turn)

        def place(points):
            return [(ahead + f * cos - w * sin, left + f * sin + w * cos, u) for f, w, u in points]

        length, width = CAR_LENGTH / 2, CAR_WIDTH / 2
        body = np.array(other.color, dtype=float)
        glass = np.array([45, 55, 68])
        faces = _box_faces(-length, length, width, 0.25, 0.95, body)
        for part in (
            faces,
            _box_faces(-length * 0.8, length * 0.35, width * 0.85, 0.95, 1.5, glass),
        ):
            placed = [(place(points), color) for points, color in part]
            # Farthest side first, so that nearer sides cover it.
            placed.sort(key=lambda face: -np.mean([np.hypot(c[0], c[1]) for c in face[0]]))
            for corners, color in placed:
                self._shape(draw, weather, corners, color)

        # Lights go on whichever end faces us.
        away = cos * ahead + sin * left > 0
        end = -length if away else length
        bright = weather.light < 0.7
        if away:
            on = other.braking
            color = (255, 40, 30) if on else (190, 25, 25) if bright else (120, 15, 15)
        else:
            on = bright
            color = (255, 250, 215)
        for side in (-1, 1):
            inner, outer = side * width * 0.55, side * width * 0.95
            lamp = [(end, inner, 0.65), (end, outer, 0.65), (end, outer, 0.85), (end, inner, 0.85)]
            self._shape(draw, weather, place(lamp), color, glow=on)


def _box_faces(back, front, half_width, low, high, color):
    """The five visible sides of a box as (corners, color), shaded so the shape reads."""
    w = half_width

    def end(f):
        return [(f, -w, low), (f, w, low), (f, w, high), (f, -w, high)]

    def side(w):
        return [(back, w, low), (front, w, low), (front, w, high), (back, w, high)]

    top = [(back, -w, high), (front, -w, high), (front, w, high), (back, w, high)]
    return [
        (end(back), color),
        (end(front), color),
        (side(-w), color * 0.75),
        (side(w), color * 0.75),
        (top, np.minimum(color * 1.2, 255)),
    ]


def _cut_at_near_plane(corners):
    """Drop the part of a shape that is behind the camera."""
    kept = []
    for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
        if a[0] >= NEAR:
            kept.append(a)
        if (a[0] >= NEAR) != (b[0] >= NEAR):
            part = (NEAR - a[0]) / (b[0] - a[0])
            kept.append(tuple(p + part * (q - p) for p, q in zip(a, b, strict=True)))
    return kept
