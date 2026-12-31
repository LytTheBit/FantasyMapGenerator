"""Compiled kernels, used when Numba is installed (several times faster)."""
import heapq

import numpy as np

try:
    from numba import njit
except ImportError:  # the pure NumPy/Python code is used instead
    njit = None

if njit:
    @njit(cache=True)
    def _hash(ix, iy, iz, seed_term):
        m = 0xFFFFFFFF
        h = ((ix * 374761393) & m) + ((iy * 668265263) & m) + ((iz * 2246822519) & m)
        h = (h + seed_term) & m
        h = ((h ^ (h >> 13)) * 1274126177) & m
        return (h ^ (h >> 16)) * (1.0 / 4294967296.0)

    @njit(cache=True)
    def value(px, py, pz, seed_term):
        """Trilinear value noise for flat coordinate arrays."""
        out = np.empty(px.size, np.float32)
        for i in range(px.size):
            fx, fy, fz = np.floor(px[i]), np.floor(py[i]), np.floor(pz[i])
            tx, ty, tz = px[i] - fx, py[i] - fy, pz[i] - fz
            tx, ty, tz = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty), tz * tz * (3 - 2 * tz)
            ix, iy, iz = np.int64(fx), np.int64(fy), np.int64(fz)
            low_high = [0.0, 0.0]
            for dz in range(2):
                a = _hash(ix, iy, iz + dz, seed_term)
                a += (_hash(ix + 1, iy, iz + dz, seed_term) - a) * tx
                b = _hash(ix, iy + 1, iz + dz, seed_term)
                b += (_hash(ix + 1, iy + 1, iz + dz, seed_term) - b) * tx
                low_high[dz] = a + (b - a) * ty
            out[i] = low_high[0] + (low_high[1] - low_high[0]) * tz
        return out

    @njit(cache=True)
    def flood(heights, visited, seeds, w, h):
        down = np.full(w * h, -1, np.int64)
        level = heights.copy()
        order = np.empty(w * h, np.int64)
        queue = [(0.0, seeds[0])]
        for k in range(1, seeds.size):
            queue.append((0.0, seeds[k]))
        heapq.heapify(queue)
        count = 0
        while len(queue) > 0:
            lv, i = heapq.heappop(queue)
            order[count] = i
            count += 1
            y, x = i // w, i % w
            for dy in range(-1, 2):
                if not 0 <= y + dy < h:
                    continue
                for dx in (-1, 0, 1):
                    j = (y + dy) * w + (x + dx + w) % w
                    if not visited[j]:
                        visited[j] = True
                        down[j] = i
                        level[j] = heights[j] if heights[j] > lv else lv + 1e-7
                        heapq.heappush(queue, (level[j], j))
        return order[:count], down, level

    @njit(cache=True)
    def accumulate(order, down, flow):
        for k in range(order.size - 1, -1, -1):
            i = order[k]
            if down[i] >= 0:
                flow[down[i]] += flow[i]
        return flow
