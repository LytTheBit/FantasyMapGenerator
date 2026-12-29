"""Drainage, lakes, erosion and river polylines."""
import heapq

import numpy as np
from scipy.ndimage import binary_dilation, label

from .noise import hash3


def flood(elev, land):
    """Priority flood from the sea. Returns (order, downstream, water level)."""
    h, w = elev.shape
    heights = elev.ravel().tolist()
    visited = bytearray((~land).ravel().astype(np.uint8).tobytes())
    down = [-1] * (h * w)
    level = list(heights)
    shores = (~land) & binary_dilation(land)
    queue = [(0.0, int(i)) for i in np.flatnonzero(shores.ravel())]
    if not queue:  # no sea at all: drain to the map's lowest point
        i = int(np.argmin(elev))
        queue, visited[i] = [(heights[i], i)], 1
    heapq.heapify(queue)
    order, push, pop = [], heapq.heappush, heapq.heappop
    while queue:
        lv, i = pop(queue)
        order.append(i)
        y, x = divmod(i, w)
        left, right = (x - 1) % w - x, (x + 1) % w - x
        for row in (-w, 0, w):
            if not 0 <= i + row < h * w:
                continue
            for dx in (left, 0, right):
                j = i + row + dx
                if not visited[j]:
                    visited[j] = 1
                    down[j] = i
                    level[j] = heights[j] if heights[j] > lv else lv + 1e-7
                    push(queue, (level[j], j))
    return order, down, np.array(level, np.float32).reshape(h, w)


def accumulate(order, down, rain):
    flow = rain.ravel().tolist()
    for i in reversed(order):
        d = down[i]
        if d >= 0:
            flow[d] += flow[i]
    return np.array(flow, np.float32).reshape(rain.shape)


def find_lakes(level, elev, land, depth):
    lakes = land & (level - elev > depth)
    labels, _ = label(lakes)
    sizes = np.bincount(labels.ravel())
    return lakes & (sizes[labels] >= 12)


def segments(flow, down, land, threshold, cell, seed):
    """River segments [x0, y0, x1, y1, flow] in base-map coordinates."""
    h, w = flow.shape
    src = np.flatnonzero((land & (flow >= threshold)).ravel())
    dst = np.array(down)[src]
    src, dst = src[dst >= 0], dst[dst >= 0]

    def position(i):
        y, x = np.divmod(i, w)
        jx = hash3(x, y, np.zeros_like(x), seed + 7) - 0.5
        jy = hash3(x, y, np.ones_like(x), seed + 8) - 0.5
        return (x + 0.5 + 0.8 * jx) * cell, (y + 0.5 + 0.8 * jy) * cell

    x0, y0 = position(src)
    x1, y1 = position(dst)
    world = w * cell
    x1 = x0 + (x1 - x0 + world / 2) % world - world / 2  # cross the seam
    return np.stack([x0, y0, x1, y1, flow.ravel()[src]], axis=1).astype(np.float32)
