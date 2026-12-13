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


def nearest_neighbor(dist, start):
    # Repeatedly visit the closest unvisited city.
    route = [start]
    remaining = np.ones(len(dist), dtype=bool)
    remaining[start] = False

    while remaining.any():
        choices = np.where(remaining, dist[route[-1]], np.inf)
        city = int(choices.argmin())
        route.append(city)
        remaining[city] = False
    return np.array(route)


def two_opt(dist, route):
    # Find non-adjacent pairs of tour edges.
    route = np.array(route, copy=True)
    n = len(route)
    left, right = np.triu_indices(n, k=2)
    keep = (left != 0) | (right != n - 1)
    left = left[keep]
    right = right[keep]

    while len(left):
        first = route[left]
        first_next = route[(left + 1) % n]
        second = route[right]
        second_next = route[(right + 1) % n]

        # Compare the old edges with the proposed new edges.
        old_cost = dist[first, first_next] + dist[second, second_next]
        new_cost = dist[first, second] + dist[first_next, second_next]
        delta = new_cost - old_cost
        best = int(delta.argmin())
        if delta[best] >= -1e-8:
            break

        # Reverse the segment between the chosen edges.
        begin = left[best] + 1
        end = right[best] + 1
        route[begin:end] = route[begin:end][::-1]
    return route


def features(dist, current, start, remaining, distance_scale):
    # Build six normalized features for each available city.
    cities = np.flatnonzero(remaining)
    sub = dist[np.ix_(cities, cities)]
    inputs = np.zeros((len(dist), 6), dtype=np.float64)
    if not len(cities):
        return inputs

    if len(cities) > 1:
        diagonal = np.eye(len(cities), dtype=bool)
        closest = np.where(diagonal, np.inf, sub).min(axis=1)
        average = sub.sum(axis=1) / (len(cities) - 1)
    else:
        closest = np.zeros(1)
        average = np.zeros(1)

    current_dist = dist[current, cities]
    inputs[cities] = np.column_stack((
        current_dist / distance_scale,
        dist[cities, start] / distance_scale,
        closest / distance_scale,
        average / distance_scale,
        (current_dist + closest) / distance_scale,
        np.full(len(cities), len(cities) / len(dist)),
    ))
    return inputs


def scale(dist):
    # Use the mean off-diagonal distance as the scale.
    n = len(dist)
    return max(dist.sum() / (n * (n - 1)), 1e-8)


def predict_route(model, dist, start):
    # Let the MLP choose the next available city.
    route = [start]
    remaining = np.ones(len(dist), dtype=bool)
    remaining[start] = False
    distance_scale = scale(dist)

    while remaining.any():
        inputs = features(dist, route[-1], start, remaining, distance_scale)
        probs, _ = model.forward(inputs[None], remaining[None])
        city = int(probs[0].argmax())
        route.append(city)
        remaining[city] = False
    return np.array(route)


def lower_bound(dist):
    # Minimum spanning tree plus two edges incident to city 0.
    sub = dist[1:, 1:]
    used = np.zeros(len(sub), dtype=bool)
    cost = np.full(len(sub), np.inf)
    cost[0] = 0
    total = 0.0

    for _ in sub:
        city = int(np.argmin(np.where(used, np.inf, cost)))
        total += cost[city]
        used[city] = True
        cost = np.minimum(cost, sub[city])
    return total + np.sort(dist[0, 1:])[:2].sum()
