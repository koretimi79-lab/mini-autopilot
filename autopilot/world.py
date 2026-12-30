"""The simulated world: our car, the other cars, and how they move."""

from dataclasses import dataclass, field

import numpy as np

from autopilot.road import LEFT_LANE, RIGHT_LANE, Road

DT = 0.05  # seconds per step, so 20 steps a second
WHEELBASE = 2.8
CAR_LENGTH = 4.6
CAR_WIDTH = 1.9
MAX_STEER = np.radians(30)
MAX_STEER_RATE = np.radians(60)  # per second
MAX_BRAKE = 8.0
MAX_ACCEL = 3.0


@dataclass
class Car:
    """Our car. Position is the middle of the car."""

    x: float
    y: float
    heading: float
    speed: float = 0.0
    steer: float = 0.0
    accel: float = 0.0

    def move(self, steer, accel):
        """Kinematic bicycle model: the front wheel sets how fast the heading turns."""
        wanted = np.clip(steer, -MAX_STEER, MAX_STEER)
        change = np.clip(wanted - self.steer, -MAX_STEER_RATE * DT, MAX_STEER_RATE * DT)
        self.steer = float(self.steer + change)
        self.accel = float(np.clip(accel, -MAX_BRAKE, MAX_ACCEL))
        self.speed = max(0.0, self.speed + self.accel * DT)
        self.heading += self.speed / WHEELBASE * np.tan(self.steer) * DT
        self.x += self.speed * np.cos(self.heading) * DT
        self.y += self.speed * np.sin(self.heading) * DT


@dataclass
class TrafficCar:
    """Another car. It follows its lane exactly and heads for its target speed."""

    s: float
    lane: float
    speed: float
    target_speed: float
    color: tuple = (178, 34, 34)
    braking: bool = False
    brake_rate: float = 7.0

    @property
    def oncoming(self):
        return self.lane == LEFT_LANE

    def move(self, road):
        change = self.target_speed - self.speed
        self.braking = change < -0.1
        self.speed += float(np.clip(change, -self.brake_rate * DT, 2.0 * DT))
        direction = -1 if self.oncoming else 1
        self.s = (self.s + direction * self.speed * DT) % road.length


@dataclass
class World:
    road: Road
    car: Car
    traffic: list = field(default_factory=list)
    time: float = 0.0

    @classmethod
    def start(cls, road, s=0.0, offset=0.0, heading_error=0.0, speed=0.0):
        """Put our car in the right lane, `offset` meters left of the lane center."""
        x, y, heading = road.to_world(s, RIGHT_LANE + offset)
        return cls(road, Car(float(x), float(y), float(heading + heading_error), speed))

    def step(self, steer, accel):
        self.car.move(steer, accel)
        for other in self.traffic:
            other.move(self.road)
        self.time += DT

    def lane_offset(self):
        """Meters our car is left of the center of its lane."""
        return self.road.to_road(self.car.x, self.car.y)[1] - RIGHT_LANE

    def lead_car(self):
        """The nearest car ahead in our lane and the bumper-to-bumper gap, or (None, inf)."""
        s, _ = self.road.to_road(self.car.x, self.car.y)
        lead, best = None, np.inf
        for other in self.traffic:
            ahead = self.road.distance_ahead(s, other.s)
            if not other.oncoming and 0 < ahead < best:
                lead, best = other, ahead
        return lead, best - CAR_LENGTH

    def crashed(self):
        lead, gap = self.lead_car()
        return lead is not None and gap <= 0

    def to_car_frame(self, x, y):
        """World points as (meters ahead, meters left) of our car."""
        dx, dy = np.asarray(x) - self.car.x, np.asarray(y) - self.car.y
        cos, sin = np.cos(self.car.heading), np.sin(self.car.heading)
        return dx * cos + dy * sin, -dx * sin + dy * cos
