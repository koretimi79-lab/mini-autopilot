"""Random closed-loop roads, and the math for moving between road and world positions.

A road position is (s, d): s is meters along the center line, d is meters to the left of it.
"""

import numpy as np

LANE_WIDTH = 3.6
RIGHT_LANE = -LANE_WIDTH / 2  # we drive on the right
LEFT_LANE = LANE_WIDTH / 2
SPACING = 0.5  # meters between center line points
MIN_RADIUS = 18.0  # tightest bend allowed


def wrap_angle(angle):
    """Bring an angle into the range -pi to pi."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


class Road:
    def __init__(self, seed):
        self.seed = seed
        rng = np.random.default_rng(seed)
        while True:
            points = _random_loop(rng)
            curvature = _curvature(points)
            if np.abs(curvature).max() < 1 / MIN_RADIUS:
                break
        self.points = points
        self.curvature = curvature
        self.count = len(points)
        self.step = float(np.linalg.norm(points[1] - points[0]))
        self.length = self.step * self.count
        ahead = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
        self.heading = np.arctan2(ahead[:, 1], ahead[:, 0])
        self.tangent = np.stack([np.cos(self.heading), np.sin(self.heading)], axis=1)
        self.normal = np.stack([-self.tangent[:, 1], self.tangent[:, 0]], axis=1)

    def to_world(self, s, d):
        """World x, y and road heading at road position (s, d). Accepts arrays."""
        position = np.asarray(s, dtype=float) / self.step
        i = np.floor(position).astype(int)
        part = position - i
        i, j = i % self.count, (i + 1) % self.count
        turn = wrap_angle(self.heading[j] - self.heading[i])
        heading = self.heading[i] + part * turn
        x = self.points[i, 0] * (1 - part) + self.points[j, 0] * part - np.sin(heading) * d
        y = self.points[i, 1] * (1 - part) + self.points[j, 1] * part + np.cos(heading) * d
        return x, y, heading

    def to_road(self, x, y):
        """Road position (s, d) of a world point, from the nearest center line point."""
        offset = np.array([x, y]) - self.points
        i = int(np.argmin((offset**2).sum(axis=1)))
        s = i * self.step + offset[i] @ self.tangent[i]
        return float(s % self.length), float(offset[i] @ self.normal[i])

    def distance_ahead(self, s_from, s_to):
        """Meters from s_from forward to s_to. Negative when s_to is behind."""
        half = self.length / 2
        return (s_to - s_from + half) % self.length - half


def _random_loop(rng):
    """A circle with random waves added to its radius. It can never cross itself."""
    angle = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    radius = np.ones_like(angle)
    for waves in range(2, 8):
        size = rng.uniform(0, 0.45) / waves
        radius += size * np.cos(waves * angle + rng.uniform(0, 2 * np.pi))
    radius *= rng.uniform(75, 125)
    loop = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
    if rng.random() < 0.5:  # drive half of the roads the other way round
        loop = loop[::-1]

    # Space the points evenly along the road.
    closed = np.vstack([loop, loop[:1]])
    travelled = np.append(0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1)))
    count = int(travelled[-1] / SPACING)
    even = np.linspace(0, travelled[-1], count, endpoint=False)
    return np.stack([np.interp(even, travelled, closed[:, k]) for k in (0, 1)], axis=1)


def _curvature(points):
    """Turning per meter at each point (1 / radius). Positive bends left."""
    step = np.roll(points, -1, axis=0) - points
    heading = np.arctan2(step[:, 1], step[:, 0])
    return wrap_angle(heading - np.roll(heading, 1)) / np.linalg.norm(step, axis=1)
