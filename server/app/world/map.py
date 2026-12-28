from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

TILE_SIZE = 32
MAP_W = 56
MAP_H = 36
DEFAULT_WALK_SPEED_TILES_PER_MIN = 2.5


@dataclass(frozen=True)
class PathPlan:
    waypoints: list[tuple[int, int]]
    distance_tiles: float
    eta_sim_min: float

    def to_pixel_waypoints(self, tile_size: int = TILE_SIZE) -> list[dict[str, float]]:
        return [
            {"x": x * tile_size + tile_size * 0.5, "y": y * tile_size + tile_size * 0.5}
            for x, y in self.waypoints
        ]


class TownMap:
    """56x36 tile navigation grid matching miniverse/scripts/world.gd."""

    def __init__(self, width: int = MAP_W, height: int = MAP_H, tile_size: int = TILE_SIZE) -> None:
        self.width = width
        self.height = height
        self.tile_size = tile_size
        self.blocked: set[tuple[int, int]] = set()
        self._build_default_obstacles()

    def _build_default_obstacles(self) -> None:
        # Outer forest border (matches NavigationRegion2D outline margin of ~96px / 2-3 tiles)
        for x in range(self.width):
            for y in (0, 1, self.height - 2, self.height - 1):
                self.blocked.add((x, y))
        for y in range(self.height):
            for x in (0, 1, self.width - 2, self.width - 1):
                self.blocked.add((x, y))

        # Organic park pond matching world.gd (pond_center_px = 1376, 848; rx=140, ry=92)
        cx, cy = 1376.0, 848.0
        for y in range(23, 30):
            for x in range(39, 48):
                px = x * self.tile_size + self.tile_size * 0.5
                py = y * self.tile_size + self.tile_size * 0.5
                d = math.hypot((px - cx) / 140.0, (py - cy) / 92.0)
                if d <= 0.96:
                    self.blocked.add((x, y))
        # Wooden overlook dock is walkable
        for x in range(38, 41):
            self.blocked.discard((x, 26))

        # Building footprints matching miniverse/scenes/world.tscn (px -> tiles)
        # MapleCottage (288,280), BirchCottage (544,280), Clinic (896,280),
        # Workshop (1248,280), CloverHouse (1536,280), Cafe (384,574), Fountain (896,528)
        building_rects = [
            (7, 8, 4, 2),    # Maple Cottage
            (15, 8, 4, 2),   # Birch Cottage
            (26, 8, 4, 2),   # Doctor's Clinic
            (37, 8, 4, 2),   # Engineer's Workshop
            (46, 8, 4, 2),   # Clover House
            (10, 17, 4, 2),  # Sunny Cup Cafe
            (27, 16, 2, 1),  # Town Square Fountain
        ]
        for bx, by, bw, bh in building_rects:
            for yy in range(by, by + bh):
                for xx in range(bx, bx + bw):
                    self.blocked.add((xx, yy))

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def is_walkable(self, x: int, y: int) -> bool:
        return self.in_bounds(x, y) and (x, y) not in self.blocked

    def nearest_walkable(self, x: int, y: int, max_radius: int = 4) -> tuple[int, int] | None:
        x = max(0, min(self.width - 1, x))
        y = max(0, min(self.height - 1, y))
        if self.is_walkable(x, y):
            return (x, y)
        for r in range(1, max_radius + 1):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if abs(dx) == r or abs(dy) == r:
                        nx, ny = x + dx, y + dy
                        if self.is_walkable(nx, ny):
                            return (nx, ny)
        return None

    def tile_to_px(self, x: int, y: int) -> tuple[float, float]:
        return (x * self.tile_size + self.tile_size * 0.5, y * self.tile_size + self.tile_size * 0.5)

    def px_to_tile(self, px: float, py: float) -> tuple[int, int]:
        return (int(px // self.tile_size), int(py // self.tile_size))

    def find_path(
        self,
        start: tuple[int, int],
        goal: tuple[int, int],
        *,
        allow_diagonal: bool = False,
        speed_tiles_per_min: float = DEFAULT_WALK_SPEED_TILES_PER_MIN,
    ) -> PathPlan | None:
        s = self.nearest_walkable(*start)
        g = self.nearest_walkable(*goal)
        if s is None or g is None:
            return None
        if s == g:
            return PathPlan(waypoints=[s], distance_tiles=0.0, eta_sim_min=0.0)

        neighbors = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        if allow_diagonal:
            neighbors.extend([(1, 1), (1, -1), (-1, 1), (-1, -1)])

        def heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
            if allow_diagonal:
                return math.hypot(a[0] - b[0], a[1] - b[1])
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        open_heap: list[tuple[float, tuple[int, int]]] = [(heuristic(s, g), s)]
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {s: 0.0}

        while open_heap:
            _, cur = heapq.heappop(open_heap)
            if cur == g:
                raw: list[tuple[int, int]] = [cur]
                while cur in came_from:
                    cur = came_from[cur]
                    raw.append(cur)
                raw.reverse()
                smoothed = _smooth_collinear(raw)
                dist = sum(
                    math.hypot(raw[i + 1][0] - raw[i][0], raw[i + 1][1] - raw[i][1])
                    for i in range(len(raw) - 1)
                )
                eta = dist / max(0.1, speed_tiles_per_min)
                return PathPlan(waypoints=smoothed, distance_tiles=round(dist, 2), eta_sim_min=round(eta, 2))

            for dx, dy in neighbors:
                nx, ny = cur[0] + dx, cur[1] + dy
                if not self.is_walkable(nx, ny):
                    continue
                if dx != 0 and dy != 0:
                    # Prevent cutting across blocked corners
                    if not (self.is_walkable(cur[0] + dx, cur[1]) and self.is_walkable(cur[0], cur[1] + dy)):
                        continue
                step = math.hypot(dx, dy)
                tentative = g_score[cur] + step
                if tentative < g_score.get((nx, ny), math.inf):
                    came_from[(nx, ny)] = cur
                    g_score[(nx, ny)] = tentative
                    heapq.heappush(open_heap, (tentative + heuristic((nx, ny), g), (nx, ny)))

        return None


def _smooth_collinear(path: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if len(path) <= 2:
        return path
    result = [path[0]]
    for i in range(1, len(path) - 1):
        px, py = result[-1]
        cx, cy = path[i]
        nx, ny = path[i + 1]
        if (cx - px, cy - py) != (nx - cx, ny - cy):
            result.append((cx, cy))
    result.append(path[-1])
    return result
