"""Rasterize audited footprints into a free-space grid and search it with A*.

The grid is the substrate for two things the surveyed planner cannot do:

* ``astar`` answers "can the vehicle drive there at all, and how" without any
  hand-written edge list, so the answer is an independent check on the survey.
* ``AutoTopology`` (see ``topology.py``) retracts the same free space to a
  corridor graph, which is what the slow system should be choosing over.
"""
from dataclasses import dataclass
import heapq
import math

import numpy as np
from scipy import ndimage


def footprints(colliders, visual, exclusion):
    """Flatten the audited obstacle set into axis-aligned rectangles.

    Same filter as ``v8_topology.planner.Clearance`` so grid and survey agree.
    """
    rects = []
    for name, b in colliders.items():
        if name.startswith(("/World/Ground/", "/World/Robot/", "/World/RangerMini/")):
            continue
        if b[2] <= .82 and b[5] >= .12:
            rects.append((b[0], b[1], b[3], b[4]))
    for _name, b in visual:
        rects.append((b[0], b[1], b[2], b[3]))
    rects.append(tuple(exclusion[:4]))
    return rects


@dataclass
class FreeSpace:
    """Boolean occupancy plus a Euclidean distance field on a metric grid."""

    rects: list
    bounds: tuple
    res: float = .10
    radius: float = .60
    scope: object = None        # optional list of rectangles the task may use

    def __post_init__(self):
        (x0, y0), (x1, y1) = self.bounds
        self.nx = int(round((x1 - x0) / self.res))
        self.ny = int(round((y1 - y0) / self.res))
        self.xs = x0 + (np.arange(self.nx) + .5) * self.res
        self.ys = y0 + (np.arange(self.ny) + .5) * self.res
        occ = np.zeros((self.ny, self.nx), bool)
        for a, b, c, d in self.rects:
            i0 = int(np.searchsorted(self.xs, min(a, c), "left"))
            i1 = int(np.searchsorted(self.xs, max(a, c), "right"))
            j0 = int(np.searchsorted(self.ys, min(b, d), "left"))
            j1 = int(np.searchsorted(self.ys, max(b, d), "right"))
            if i1 > i0 and j1 > j0:
                occ[j0:j1, i0:i1] = True
        if self.scope is not None:
            allowed = np.zeros_like(occ)
            for a, b, c, d in self.scope:
                i0 = int(np.searchsorted(self.xs, min(a, c), "left"))
                i1 = int(np.searchsorted(self.xs, max(a, c), "right"))
                j0 = int(np.searchsorted(self.ys, min(b, d), "left"))
                j1 = int(np.searchsorted(self.ys, max(b, d), "right"))
                if i1 > i0 and j1 > j0:
                    allowed[j0:j1, i0:i1] = True
            occ |= ~allowed
        self.occ = occ
        self.dist = ndimage.distance_transform_edt(~occ) * self.res

    # -- sampling -----------------------------------------------------------
    def index(self, xy):
        i = int((xy[0] - self.xs[0]) / self.res + .5)
        j = int((xy[1] - self.ys[0]) / self.res + .5)
        if not (0 <= i < self.nx and 0 <= j < self.ny):
            raise ValueError(f"{tuple(np.round(xy, 2))} leaves the grid")
        return j, i

    def clearance(self, xy):
        j, i = self.index(xy)
        return float(self.dist[j, i])

    def segment_clearance(self, a, b, step=.08):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = min(4000, max(2, int(math.ceil(np.linalg.norm(b - a) / step)) + 1))
        t = np.linspace(0., 1., n)[:, None]
        pts = a + t * (b - a)
        idx = np.column_stack([(pts[:, 1] - self.ys[0]) / self.res + .5,
                               (pts[:, 0] - self.xs[0]) / self.res + .5]).astype(int)
        idx[:, 0] = np.clip(idx[:, 0], 0, self.ny - 1)
        idx[:, 1] = np.clip(idx[:, 1], 0, self.nx - 1)
        return float(self.dist[idx[:, 0], idx[:, 1]].min())

    def free(self, xy):
        return self.clearance(xy) >= self.radius

    # -- search -------------------------------------------------------------
    def astar(self, start, goal, penalty=.0):
        """8-connected A* honouring ``radius``; returns the polyline in metres."""
        s, g = self.index(start), self.index(goal)
        for name, cell in (("start", s), ("goal", g)):
            if not self._open(cell):
                raise ValueError(f"{name} {tuple(np.round(start if cell is s else goal, 2))}"
                                 f" sits inside an inflated obstacle")
        ny, nx = self.occ.shape
        gscore = np.full((ny, nx), np.inf)
        gscore[s] = 0.
        parent = -np.ones((ny, nx, 2), np.int32)
        open_heap = [(0., 0., s)]
        seen = np.zeros((ny, nx), bool)
        moves = [(1, 0, 1.), (-1, 0, 1.), (0, 1, 1.), (0, -1, 1.),
                 (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)),
                 (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]
        ticks = 0
        while open_heap:
            _, _, (j, i) = heapq.heappop(open_heap)
            if seen[j, i]:
                continue
            seen[j, i] = True
            if (j, i) == g:
                return self._unwind(parent, s, g)
            base = gscore[j, i]
            for dj, di, step in moves:
                nj, ni = j + dj, i + di
                if not (0 <= nj < ny and 0 <= ni < nx) or seen[nj, ni]:
                    continue
                if not self._open((nj, ni)):
                    continue
                if dj and di and not (self._open((j, ni)) and self._open((nj, i))):
                    continue
                cost = base + step * self.res
                if penalty:
                    cost += penalty * step * self.res / max(self.dist[nj, ni], .05)
                if cost >= gscore[nj, ni]:
                    continue
                gscore[nj, ni] = cost
                parent[nj, ni] = (j, i)
                ticks += 1
                heapq.heappush(open_heap, (cost + self._h((nj, ni), g), ticks, (nj, ni)))
        raise ValueError("no free-space path between the two cells")

    def _h(self, cell, goal):
        dj, di = abs(cell[0] - goal[0]), abs(cell[1] - goal[1])
        return self.res * (max(dj, di) + (math.sqrt(2) - 1.) * min(dj, di))

    def _open(self, cell):
        return bool(np.isfinite(self.dist[cell]) and self.dist[cell] >= self.radius)

    def _unwrap(self, cell):
        return np.array([self.xs[cell[1]], self.ys[cell[0]]])

    def _unwind(self, parent, start, goal):
        cells = [goal]
        while cells[-1] != start:
            j, i = cells[-1]
            cells.append((int(parent[j, i, 0]), int(parent[j, i, 1])))
        return np.array([self._unwrap(c) for c in reversed(cells)])
