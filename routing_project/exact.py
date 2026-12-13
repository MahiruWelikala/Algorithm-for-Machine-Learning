import csv
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from routing import length, load_distances, valid

RESULTS = Path(__file__).parent / 'results'


def cycles(n, edges):
    # Find the connected cycles in a degree-two solution.
    neighbors = [[] for _ in range(n)]
    for first, second in edges:
        neighbors[first].append(second)
        neighbors[second].append(first)
    if any(len(row) != 2 for row in neighbors):
        raise ValueError('Solution is not a cycle cover')

    seen = set()
    groups = []
    for start in range(n):
        if start in seen:
            continue
        group = []
        previous = -1
        current = start
        while current not in seen:
            group.append(current)
            seen.add(current)
            following = next(city for city in neighbors[current] if city != previous)
            previous = current
            current = following
        groups.append(group)
    return groups


def solve(dist, limit=45):
    # Use one binary variable per undirected edge.
    n = len(dist)
    first, second = np.triu_indices(n, 1)
    costs = dist[first, second]
    cuts = []
    start = time.perf_counter()
    bound = 0.0

    while time.perf_counter() - start < limit:
        matrix = lil_matrix((n + len(cuts), len(first)))

        # Require two incident edges at every city.
        for city in range(n):
            incident = (first == city) | (second == city)
            matrix[city, incident] = 1

        # Exclude each previously found subtour.
        for i, group in enumerate(cuts):
            inside = np.isin(first, group) & np.isin(second, group)
            matrix[n + i, inside] = 1
        upper = np.r_[np.full(n, 2), [len(group) - 1 for group in cuts]]
        lower = np.r_[np.full(n, 2), np.full(len(cuts), -np.inf)]
        remaining = limit - (time.perf_counter() - start)
        if remaining <= 0:
            break

        result = milp(
            costs,
            integrality=np.ones(len(first)),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(matrix.tocsr(), lower, upper),
            options={'time_limit': remaining, 'mip_rel_gap': 0.0},
        )

        # Preserve the strongest solver lower bound.
        dual = getattr(result, 'mip_dual_bound', None)
        if dual is not None and np.isfinite(dual):
            bound = max(bound, dual)
        if result.x is None:
            break

        chosen = result.x > 0.5
        groups = cycles(n, zip(first[chosen], second[chosen]))
        print(f'Cycles: {len(groups)} | lower bound: {bound:.2f}', flush=True)
        if len(groups) == 1:
            return np.array(groups[0]), bound, result.status == 0
        if result.status != 0:
            break
        cuts.extend(groups)
    return None, bound, False


def main():
    # Solve the supplied matrix and save the closed tour.
    RESULTS.mkdir(exist_ok=True)
    output = RESULTS / 'exact_route.csv'
    output.unlink(missing_ok=True)
    names, dist = load_distances()
    route, bound, proven = solve(dist)
    if route is None:
        print(f'No connected exact-solver tour found. Lower bound: {bound:.2f}')
        return

    assert valid(route, len(dist))
    cost = length(dist, route)
    print(f'Exact solver tour: {cost:.2f} | bound: {bound:.2f} | proven: {proven}')
    closed = np.r_[route, route[0]]
    with open(output, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['step', 'city', 'leg_distance'])
        for i, city in enumerate(closed):
            leg = 0 if i == 0 else dist[closed[i - 1], city]
            writer.writerow([i, names[city], leg])


if __name__ == '__main__':
    main()
