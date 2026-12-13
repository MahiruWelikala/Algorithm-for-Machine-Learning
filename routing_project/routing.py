import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / 'data' / 'tsp_data_100_distance_matrix.csv'


def load_distances(path=DATA):
    # Read and validate the symmetric distance matrix.
    with open(path, newline='') as file:
        rows = list(csv.reader(file))
    if not rows:
        raise ValueError('Empty distance matrix')

    names = rows[0][1:]
    row_names = [row[0] for row in rows[1:] if row]
    dist = np.array([row[1:] for row in rows[1:]], dtype=np.float64)

    if names != row_names or len(set(names)) != len(names):
        raise ValueError('City labels do not match')
    if len(names) < 3 or dist.shape != (len(names), len(names)):
        raise ValueError('Invalid matrix size')
    if not np.isfinite(dist).all() or (dist < 0).any():
        raise ValueError('Distances must be finite and non-negative')
    if not np.array_equal(dist, dist.T) or np.any(dist.diagonal() != 0):
        raise ValueError('Matrix must be symmetric with a zero diagonal')
    return names, dist


def length(dist, route):
    # Include the edge back to the starting city.
    return float(dist[route, np.roll(route, -1)].sum())


def valid(route, n):
    # Check that every city appears exactly once.
    return len(route) == n and set(route) == set(range(n))


def scale(dist):
    # Use the mean off-diagonal distance as the scale.
    n = len(dist)
    return max(dist.sum() / (n * (n - 1)), 1e-8)
