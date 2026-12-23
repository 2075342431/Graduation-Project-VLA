"""Derive a routable corridor graph from free space instead of from a survey.

Pipeline (every step is metric and derived from the map, no hand-written edges):

1. threshold the clearance field at the robot radius -> drivable mask;
2. thin the mask to a one-pixel medial axis (Zhang-Suen);
3. cut spurs shorter than a set length, so corner hairs do not become edges;
4. contract degree-2 pixel chains into corridor edges and junction clusters
   into nodes;
5. route with A* on that graph and enumerate the k cheapest alternatives by
   banning one edge of the incumbent at a time.

The slow system therefore chooses among ``alternatives`` produced from the map;
it never has to invent geometry, and the graph is rebuilt whenever the map is.
"""
from dataclasses import dataclass, field
import heapq
import math

import numpy as np

from .freespace import FreeSpace


def _neighbours(img):
    p = np.pad(img, 1)
    return [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:],
            p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]


def thin(mask):
    """Zhang-Suen thinning; returns a one-pixel-wide skeleton."""
    img = mask.astype(np.uint8).copy()
    changed = True
    while changed:
        changed = False
        for phase in (0, 1):
            P2, P3, P4, P5, P6, P7, P8, P9 = _neighbours(img)
            B = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
            seq = (P2, P3, P4, P5, P6, P7, P8, P9, P2)
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
            if phase == 0:
                drop = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & (P2 * P4 * P6 == 0) & (P4 * P6 * P8 == 0)
            else:
                drop = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & (P2 * P4 * P8 == 0) & (P2 * P6 * P8 == 0)
            if drop.any():
                img[drop] = 0
                changed = True
    return img.astype(bool)


def _deg(skel, j, i):
    p = np.pad(skel, 1)
    return int(p[j:j + 3, i:i + 3].sum() - skel[j, i])


def prune_spurs(skel, limit_px):
    """Eat leaf chains up to ``limit_px`` long, repeatedly."""
    skel = skel.copy()
    for _ in range(3):
        removed = 0
        ys, xs = np.nonzero(skel)
        for j, i in zip(ys, xs):
            if not skel[j, i] or _deg(skel, j, i) != 1:
                continue
            chain = [(j, i)]
            prev = None
            cur = (j, i)
            while True:
                nb = [(cur[0] + dj, cur[1] + di) for dj in (-1, 0, 1) for di in (-1, 0, 1)
                      if (dj, di) != (0, 0) and 0 <= cur[0] + dj < skel.shape[0]
                      and 0 <= cur[1] + di < skel.shape[1] and skel[cur[0] + dj, cur[1] + di]]
                nb = [p for p in nb if p != prev]
                if len(nb) != 1:
                    break
                prev, cur = cur, nb[0]
                chain.append(cur)
                if len(chain) > limit_px:
                    break
                if _deg(skel, *cur) > 2:
                    break
            if len(chain) <= limit_px:
                for jj, ii in chain[:-1]:
                    skel[jj, ii] = False
                removed += 1
        if not removed:
            break
    return skel


@dataclass
class Edge:
    key: int
    a: int
    b: int
    xy: np.ndarray
    length: float
    clearance: float
    cost: float


@dataclass
class Topology:
    fs: FreeSpace
    nodes: dict = field(default_factory=dict)
    edges: dict = field(default_factory=dict)
    adjacency: dict = field(default_factory=dict)
    spurs_cut: int = 0

    @classmethod
    def build(cls, fs, radius=None, spur_m=.9, cost_k=.5):
        radius = fs.radius if radius is None else radius
        mask = fs.dist >= radius
        skel = prune_spurs(thin(mask), max(2, int(round(spur_m / fs.res))))
        topo = cls(fs=fs)
        topo._from_skeleton(skel, cost_k)
        return topo

    # -- skeleton -> graph --------------------------------------------------
    def _from_skeleton(self, skel, cost_k):
        res = self.fs.res
        ys, xs = np.nonzero(skel)
        ids = {(j, i): n for n, (j, i) in enumerate(zip(ys, xs))}
        xy = np.column_stack([self.fs.xs[xs], self.fs.ys[ys]])

        def nbrs(j, i):
            out = []
            for dj in (-1, 0, 1):
                for di in (-1, 0, 1):
                    if (dj, di) == (0, 0):
                        continue
                    n = ids.get((j + dj, i + di))
                    if n is not None:
                        out.append(n)
            return out

        adj = {n: nbrs(j, i) for n, (j, i) in enumerate(ids)}
        deg = {n: len(v) for n, v in adj.items()}

        # cluster adjacent junction pixels (degree >= 3) into one node
        parent = {n: n for n in adj}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        junctions = [n for n in adj if deg[n] >= 3]
        for n in junctions:
            for m in adj[n]:
                if deg.get(m, 0) >= 3:
                    union(n, m)
        clusters = {}
        for n in junctions:
            clusters.setdefault(find(n), []).append(n)

        key_of = {}
        for root, members in clusters.items():
            key = len(self.nodes)
            pts = xy[members]
            self.nodes[key] = tuple(pts.mean(0))
            for m in members:
                key_of[m] = key

        # walk chains between junction clusters / endpoints
        seen = set()
        edge_key = 0
        starts = [n for n in adj if deg[n] != 2]
        for start in starts:
            for first in adj[start]:
                if (start, first) in seen:
                    continue
                chain = [start, first]
                seen.add((start, first))
                seen.add((first, start))
                prev, cur = start, first
                while deg.get(cur, 0) == 2:
                    nxt = [m for m in adj[cur] if m != prev][0]
                    seen.add((cur, nxt))
                    seen.add((nxt, cur))
                    chain.append(nxt)
                    prev, cur = cur, nxt
                    if cur == start:
                        break
                if cur == start and len(chain) < 4:
                    continue
                a = key_of.get(start)
                if a is None:
                    a = self._endpoint(xy[start])
                    key_of[start] = a
                b = key_of.get(cur)
                if b is None:
                    b = self._endpoint(xy[cur])
                    key_of[cur] = b
                pts = xy[chain]
                if a == b and len(chain) < 3:
                    continue
                edge_key = self._add_edge(edge_key, a, b, pts, cost_k)
        self.spurs_cut = 0

    def _endpoint(self, xy):
        key = len(self.nodes)
        self.nodes[key] = tuple(xy)
        return key

    def _add_edge(self, key, a, b, pts, cost_k):
        # drop duplicates in the polyline so length/clearance stay honest
        keep = [pts[0]]
        for p in pts[1:]:
            if np.linalg.norm(p - keep[-1]) > 1e-9:
                keep.append(p)
        pts = np.asarray(keep, float)
        if len(pts) < 2:
            return key
        length = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        clr = float(min(self.fs.clearance(p) for p in pts))
        cost = length * (1. + cost_k * max(0., 1.0 - clr))
        e = Edge(key, a, b, pts, length, clr, cost)
        self.edges[key] = e
        self.adjacency.setdefault(a, set()).add(key)
        self.adjacency.setdefault(b, set()).add(key)
        for n in (a, b):
            self.adjacency.setdefault(n, set())
        return key + 1

    # -- queries ------------------------------------------------------------
    def degree(self, node):
        return len(self.adjacency.get(node, ()))

    def junctions(self, minimum=3):
        return [n for n in self.adjacency if self.degree(n) >= minimum]

    def attach(self, xy, limit=4.0):
        for n in sorted(self.nodes, key=lambda n: math.dist(xy, self.nodes[n])):
            if math.dist(xy, self.nodes[n]) > limit:
                break
            if self.fs.segment_clearance(xy, self.nodes[n], .06) >= self.fs.radius:
                return n
        raise ValueError(f"no corridor within {limit:.1f} m of {tuple(np.round(xy, 2))}")

    def route(self, start, goal, banned=frozenset()):
        return self._search(self.attach(start), self.attach(goal), banned, start, goal)

    def _search(self, s, g, banned, start_xy, goal_xy):
        frontier = [(0., 0, 0., s, ())]
        best = {s: 0.}
        ticks = 0
        while frontier:
            _, _, cost, node, path = heapq.heappop(frontier)
            if cost > best.get(node, math.inf) + 1e-9:
                continue
            if node == g:
                pts = [np.asarray(start_xy, float)]
                for k in path:
                    e = self.edges[k]
                    seq = e.xy if math.dist(pts[-1], e.xy[0]) < math.dist(pts[-1], e.xy[-1]) else e.xy[::-1]
                    pts.extend(seq[0 if len(pts) == 1 else 1:])
                pts.append(np.asarray(goal_xy, float))
                return {"edges": list(path), "xy": np.vstack(pts),
                        "length": float(sum(self.edges[k].length for k in path)),
                        "cost": float(cost),
                        "clearance": float(min([self.edges[k].clearance for k in path] or [np.inf])),
                        "nodes": [s, *[self.edges[k].b if self.edges[k].a == s else self.edges[k].a
                                       for k in path]]}
            for k in self.adjacency.get(node, ()):
                if k in banned:
                    continue
                e = self.edges[k]
                nxt = e.b if e.a == node else e.a
                total = cost + e.cost
                if total >= best.get(nxt, math.inf) - 1e-9:
                    continue
                best[nxt] = total
                ticks += 1
                heapq.heappush(frontier, (total + math.dist(self.nodes[nxt], self.nodes[g]),
                                          ticks, total, nxt, (*path, k)))
        raise ValueError("no admissible corridor route")

    def alternatives(self, start, goal, k=3):
        best = self.route(start, goal)
        out, seen = [best], {frozenset(best["edges"])}
        for ban in best["edges"]:
            try:
                alt = self.route(start, goal, banned={ban})
            except ValueError:
                continue
            sig = frozenset(alt["edges"])
            if sig in seen:
                continue
            seen.add(sig)
            out.append(alt)
            if len(out) >= k:
                break
        return sorted(out, key=lambda r: r["cost"])

    def divergence(self, a, b):
        shared = set(b["nodes"])
        common = [n for n in a["nodes"] if n in shared]
        return common[-1] if common else None
