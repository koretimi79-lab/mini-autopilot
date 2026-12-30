"""Draws the demo window: the road, what the autopilot thinks, and the dials."""

import numpy as np
import pygame

from autopilot.camera import WEATHER, Camera
from autopilot.perception import PATH_DISTANCES
from autopilot.world import CAR_LENGTH, CAR_WIDTH

VIEW = pygame.Rect(0, 0, 960, 480)
SIZE = (1280, 600)
SCALE = 1.5  # the view is drawn at 640 x 320 and enlarged, which keeps it quick

BACKGROUND = (17, 20, 26)
LINE = (46, 52, 63)
TEXT = (236, 239, 244)
MUTED = (146, 154, 168)
BLUE = (64, 148, 255)
MODE_COLORS = {
    "CRUISE": (52, 168, 106),
    "CURVE": (58, 124, 214),
    "FOLLOW": (196, 138, 28),
    "BRAKE": (208, 52, 52),
    "MANUAL": (98, 106, 120),
}
MODE_NOTES = {
    "CRUISE": "Road is clear",
    "CURVE": "Slowing for a bend",
    "FOLLOW": "Keeping its distance",
    "BRAKE": "Emergency braking",
    "MANUAL": "You are driving",
}
KEYS = (
    "Space autopilot   Arrows drive   L car ahead   B make it stop or go   "
    "P block the road   W weather   N new road   Esc quit"
)


class Display:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode(SIZE)
        pygame.display.set_caption("Mini Autopilot")
        self.camera = Camera(640, 320)
        self.fonts = {size: pygame.font.Font(None, size) for size in (20, 22, 26, 34, 84)}

    def text(self, words, size, position, color=TEXT, anchor="topleft"):
        image = self.fonts[size].render(words, True, color)
        self.screen.blit(image, image.get_rect(**{anchor: position}))

    def draw(self, world, road_map, weather, seen, perception, command, tracker, message=None):
        self.screen.fill(BACKGROUND)
        view = self.camera.render(world, road_map, WEATHER[weather])
        view = pygame.surfarray.make_surface(view.swapaxes(0, 1))
        self.screen.blit(pygame.transform.smoothscale(view, VIEW.size), VIEW)
        self._path(perception.path)
        if tracker.tracking:
            self._lead(perception.path, tracker.gap, command.mode == "BRAKE")
        if message:
            bar = pygame.Rect(0, 0, 420, 54)
            bar.center = VIEW.center
            pygame.draw.rect(self.screen, BACKGROUND, bar, border_radius=8)
            self.text(message, 34, bar.center, anchor="center")
        self._dials(world, weather, command, tracker)
        self._side_panel(world, seen)

    def _to_screen(self, ahead, left, up=0.0):
        column, row = self.camera.project(ahead, left, up)
        return column * SCALE, row * SCALE

    def _path(self, path):
        """A ribbon on the road along the path the network predicted."""
        along = np.linspace(2.3, PATH_DISTANCES[-1], 40)
        distances = np.insert(PATH_DISTANCES, 0, 0)
        x, y = (np.interp(along, distances, np.insert(path[:, k], 0, 0)) for k in (0, 1))
        direction = np.arctan2(np.gradient(y), np.gradient(x))
        edges = []
        for side in (0.8, -0.8):
            ahead, left = x - side * np.sin(direction), y + side * np.cos(direction)
            edges.append([self._to_screen(a, b) for a, b in zip(ahead, left, strict=True) if a > 1])
        layer = pygame.Surface(VIEW.size, pygame.SRCALPHA)
        pygame.draw.polygon(layer, (*BLUE, 105), edges[0] + edges[1][::-1])
        for edge in edges:
            pygame.draw.aalines(layer, (*BLUE, 255), False, edge)
        self.screen.blit(layer, VIEW)

    def _lead(self, path, gap, urgent):
        """Corner marks where the network believes the car in front is."""
        rear = gap + CAR_LENGTH / 2
        x = np.interp(rear, PATH_DISTANCES, path[:, 0])
        y = np.interp(rear, PATH_DISTANCES, path[:, 1])
        if x < 1:
            return
        left, top = self._to_screen(x, y + CAR_WIDTH / 2 + 0.15, 1.65)
        right, bottom = self._to_screen(x, y - CAR_WIDTH / 2 - 0.15, 0.1)
        color = MODE_COLORS["BRAKE"] if urgent else TEXT
        arm = max(5, (right - left) * 0.2)
        for cx, cy, dx, dy in (
            (left, top, 1, 1),
            (right, top, -1, 1),
            (left, bottom, 1, -1),
            (right, bottom, -1, -1),
        ):
            corner = [(cx + dx * arm, cy), (cx, cy), (cx, cy + dy * arm)]
            pygame.draw.lines(self.screen, color, False, corner, 3)
        tag = self.fonts[26].render(f"{gap:.0f} m", True, TEXT)
        box = tag.get_rect(midbottom=((left + right) / 2, top - 10)).inflate(14, 8)
        pygame.draw.rect(self.screen, BACKGROUND, box, border_radius=5)
        self.screen.blit(tag, tag.get_rect(center=box.center))

    def _dials(self, world, weather, command, tracker):
        top = VIEW.bottom
        self.text(f"{world.car.speed * 2.237:.0f}", 84, (112, top + 14), anchor="topright")
        self.text("mph", 26, (122, top + 46), MUTED)

        pill = pygame.Rect(200, top + 20, 124, 36)
        pygame.draw.rect(self.screen, MODE_COLORS[command.mode], pill, border_radius=18)
        self.text(command.mode, 26, pill.center, (255, 255, 255), "center")
        self.text(MODE_NOTES[command.mode], 22, (200, top + 66), MUTED)

        # Steering wheel. It turns further than the road wheels, as in a real car.
        center, radius = pygame.Vector2(430, top + 50), 32
        pygame.draw.circle(self.screen, TEXT, center, radius, 5)
        for angle in (0, 120, 240):
            spoke = pygame.Vector2(0, radius - 3).rotate(angle - np.degrees(world.car.steer) * 6)
            pygame.draw.line(self.screen, TEXT, center, center + spoke, 4)

        gap = f"{tracker.gap:.0f} m" if tracker.tracking else "None"
        lead = f"{tracker.lead_speed * 2.237:.0f} mph" if tracker.tracking else "–"
        readings = (
            ("Car ahead", gap),
            ("Its speed", lead),
            ("Off center", f"{abs(world.lane_offset()) * 100:.0f} cm"),
            ("Weather", weather.capitalize()),
        )
        for i, (label, value) in enumerate(readings):
            self.text(label, 22, (500 + i * 112, top + 24), MUTED)
            self.text(value, 34, (500 + i * 112, top + 46))
        self.text(KEYS, 20, (24, SIZE[1] - 20), MUTED)

    def _side_panel(self, world, seen):
        left = VIEW.right + 20
        pygame.draw.line(self.screen, LINE, (VIEW.right, 0), (VIEW.right, SIZE[1]))
        self.text("What the network sees", 22, (left, 18), MUTED)
        small = pygame.surfarray.make_surface(seen.swapaxes(0, 1))
        self.screen.blit(pygame.transform.scale(small, (280, 140)), (left, 42))

        self.text("Map", 22, (left, 206), MUTED)
        area = pygame.Rect(left + 6, 236, 268, 340)
        points = world.road.points
        low, size = points.min(axis=0), np.ptp(points, axis=0)
        scale = min(area.width / size[0], area.height / size[1])
        shift = (np.array(area.size) - size * scale) / 2

        def place(x, y):
            across, up = (np.array([x, y]) - low) * scale + shift
            return area.left + across, area.bottom - up

        pygame.draw.lines(self.screen, (92, 100, 115), True, [place(*p) for p in points[::4]], 7)
        for other in world.traffic:
            x, y, _ = world.road.to_world(other.s, other.lane)
            pygame.draw.circle(self.screen, other.color, place(x, y), 5)
        pygame.draw.circle(self.screen, (255, 255, 255), place(world.car.x, world.car.y), 8)
        pygame.draw.circle(self.screen, BLUE, place(world.car.x, world.car.y), 6)
