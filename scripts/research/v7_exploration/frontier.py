"""从在线占据栅格和已走视点选择探索目标。"""

import math

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def cells_for(points, origin, resolution):
    return np.floor((np.asarray(points) - origin) / resolution).astype(int)


def free_path_distance(region, source_rc, resolution):
    ids = np.full(region.shape, -1, dtype=np.int32)
    count = int(np.count_nonzero(region))
    ids[region] = np.arange(count)
    left, right = ids[:, :-1], ids[:, 1:]
    above, below = ids[:-1], ids[1:]
    across = (left >= 0) & (right >= 0)
    along = (above >= 0) & (below >= 0)
    a = np.concatenate((left[across], above[along]))
    b = np.concatenate((right[across], below[along]))
    graph = coo_matrix((np.full(len(a), resolution), (a, b)), shape=(count, count)).tocsr()
    distance = np.full(region.shape, np.inf)
    distance[region] = dijkstra(graph, directed=False, indices=ids[source_rc])
    return distance


def choose_goal(grid, origin, resolution, pose, trail, excluded, use_path_distance=False):
    free = (grid >= 0) & (grid <= 25)
    if use_path_distance:
        free[[0, -1], :] = False
        free[:, [0, -1]] = False
    clearance = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * resolution
    safe = clearance >= 0.54
    _, labels = cv2.connectedComponents(safe.astype(np.uint8))
    if not safe.any():
        return None

    row, col = np.where(safe)
    x = origin[0] + (col + 0.5) * resolution
    y = origin[1] + (row + 0.5) * resolution
    points = np.column_stack((x, y))
    travel = np.linalg.norm(points - pose[:2], axis=1)
    nearest = travel.argmin()
    if travel[nearest] > 1.0:
        return None

    stride = max(1, round(0.70 / resolution))
    sample = ((row % stride == stride // 2) & (col % stride == stride // 2)
              & (labels[row, col] == labels[row[nearest], col[nearest]]) & (travel >= 2.4))
    row, col, points, travel = row[sample], col[sample], points[sample], travel[sample]
    if not len(points):
        return None
    if use_path_distance:
        candidates = np.where(safe)
        source = (candidates[0][nearest], candidates[1][nearest])
        region = (labels == labels[source])
        travel = free_path_distance(region, source, resolution)[row, col]

    history = np.array(trail or [pose[:2]])
    novelty = np.linalg.norm(points[:, None] - history, axis=2).min(axis=1)
    keep = (novelty >= 1.7) & np.isfinite(travel)
    if excluded:
        keep &= np.linalg.norm(points[:, None] - np.array(excluded), axis=2).min(axis=1) >= 1.25
    if not keep.any():
        return None

    diameter = 2 * round(2.6 / resolution) + 1
    gain = cv2.boxFilter((grid < 0).astype(np.float32), -1, (diameter, diameter),
                         borderType=cv2.BORDER_CONSTANT)[row, col]
    score = (4.0 * gain + 0.48 * np.minimum(novelty, 5.5)
             + 0.20 * np.minimum(clearance[row, col], 1.4) - 0.16 * travel)
    score[~keep] = -np.inf
    index = int(score.argmax())
    x, y = points[index]
    yaw = math.atan2(y - pose[1], x - pose[0])
    return {
        "pose": [float(x), float(y), yaw],
        "unknown_fraction_near_goal": float(gain[index]),
        "distance_to_visit_m": float(novelty[index]),
        "distance_to_robot_m": float(travel[index]),
        "clearance_m": float(clearance[row[index], col[index]]),
    }
