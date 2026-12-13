import numpy as np

from routing import features, nearest_neighbor, scale, two_opt


def synthetic(rng, n=100):
    # Generate a symmetric Euclidean distance matrix.
    points = rng.uniform(0, 100, (n, 2))
    return np.linalg.norm(points[:, None] - points[None, :], axis=2)


def examples(graphs, rng, tours=2):
    # Extract decisions from improved reference tours.
    inputs = []
    masks = []
    labels = []

    for dist in graphs:
        n = len(dist)
        distance_scale = scale(dist)
        for start in rng.choice(n, tours, replace=False):
            route = two_opt(dist, nearest_neighbor(dist, start))
            remaining = np.ones(n, dtype=bool)
            for current, target in zip(route[:-1], route[1:]):
                remaining[current] = False
                record = features(dist, current, start, remaining, distance_scale)

                inputs.append(record)
                masks.append(remaining.copy())
                labels.append(target)
    return np.array(inputs), np.array(masks), np.array(labels)


def make_data():
    # Split by graph rather than individual decision.
    rng = np.random.default_rng(2026)
    train = [synthetic(rng) for _ in range(24)]

    validation = [synthetic(rng) for _ in range(4)]
    test = [synthetic(rng) for _ in range(4)]
    return tuple(examples(graphs, rng) for graphs in (train, validation, test))
