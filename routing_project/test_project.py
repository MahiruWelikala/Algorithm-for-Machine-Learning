import unittest
from itertools import permutations

import numpy as np

from exact import cycles, solve
from model import MLP, Optimizer
from routing import (features, length, load_distances, lower_bound,
                     nearest_neighbor, predict_route, two_opt, valid)


class ProjectTests(unittest.TestCase):
    def test_matrix(self):
        # Check the original matrix and numeric precision.
        names, dist = load_distances()
        self.assertEqual(dist.shape, (100, 100))
        self.assertEqual(names[0], 'City_0')
        self.assertEqual(dist.dtype, np.float64)
        np.testing.assert_array_equal(dist, dist.T)

    def test_mask_and_gradients(self):
        # Compare backpropagation with numerical derivatives.
        model = MLP(11)
        inputs = np.random.default_rng(7).normal(size=(3, 5, 6))
        mask = np.array([
            [1, 0, 1, 1, 0],
            [1, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
        ], dtype=bool)
        labels = np.array([2, 1, 2])
        probs, _ = model.forward(inputs, mask)
        np.testing.assert_allclose(probs.sum(axis=1), 1)
        self.assertTrue((probs[~mask] == 0).all())
        _, grads = model.gradients(inputs, mask, labels)

        for param, grad in zip(model.params, grads):
            for index in np.ndindex(param.shape):
                original = param[index]
                param[index] = original + 1e-5
                plus = model.loss(model.forward(inputs, mask)[0], labels)
                param[index] = original - 1e-5
                minus = model.loss(model.forward(inputs, mask)[0], labels)
                param[index] = original
                numerical = (plus - minus) / 2e-5
                self.assertAlmostEqual(grad[index], numerical, places=6)

    def test_optimizers(self):
        # Check the first two updates against scalar reference values.
        eps = 1e-8
        expected = {
            'SGD': (0.98, 0.95),
            'Momentum': (0.98, 0.932),
            'Adam': (0.99000000005, 0.980091921995),
            'RMSprop': (1 - 0.02 / (np.sqrt(0.4) + eps),
                        1 - 0.02 / (np.sqrt(0.4) + eps)
                        - 0.03 / (np.sqrt(1.26) + eps)),
            'AdaGrad': (1 - 0.02 / (2 + eps),
                        1 - 0.02 / (2 + eps) - 0.03 / (np.sqrt(13) + eps)),
        }
        for name in Optimizer.names:
            with self.subTest(optimizer=name):
                params = [np.array([1.0])]
                optimizer = Optimizer(name, params)
                optimizer.update(params, [np.array([2.0])])
                self.assertAlmostEqual(params[0][0], expected[name][0], places=7)
                optimizer.update(params, [np.array([3.0])])
                self.assertAlmostEqual(params[0][0], expected[name][1], places=7)

    def test_initial_weights(self):
        # All optimizers must start with identical weights for a seed.
        for seed in (11, 22, 33):
            reference = MLP(seed)
            for name in Optimizer.names:
                with self.subTest(seed=seed, optimizer=name):
                    model = MLP(seed)
                    Optimizer(name, model.params)
                    for actual, expected in zip(model.params, reference.params):
                        self.assertEqual(actual.dtype, np.float64)
                        np.testing.assert_array_equal(actual, expected)
                        self.assertFalse(np.shares_memory(actual, expected))
        self.assertFalse(np.array_equal(MLP(11).params[0], MLP(22).params[0]))

    def test_tours(self):
        # Compare small tours and the lower bound with brute force.
        _, dist = load_distances()
        dist = dist[:8, :8]
        optimum = min(length(dist, (0, *order))
                      for order in permutations(range(1, 8)))
        self.assertLessEqual(lower_bound(dist), optimum + 1e-8)
        routes = [nearest_neighbor(dist, 0), predict_route(MLP(11), dist, 0)]
        for route in routes:
            improved = two_opt(dist, route)
            self.assertTrue(valid(route, 8))
            self.assertTrue(valid(improved, 8))
            self.assertLessEqual(length(dist, improved), length(dist, route) + 1e-8)
            self.assertGreaterEqual(length(dist, improved), optimum - 1e-8)

    def test_last_candidate(self):
        # A single available city must have probability one.
        _, dist = load_distances()
        mask = np.zeros(100, dtype=bool)
        mask[1] = True
        inputs = features(dist, 0, 0, mask, 53.0)
        self.assertEqual(inputs.dtype, np.float64)
        self.assertTrue(np.isfinite(inputs).all())
        probs, _ = MLP(11).forward(inputs[None], mask[None])
        self.assertEqual(probs[0, 1], 1)

    def test_empty_mask(self):
        # Reject a decision without available cities.
        inputs = np.zeros((1, 3, 6))
        mask = np.zeros((1, 3), dtype=bool)
        with self.assertRaises(ValueError):
            MLP(11).forward(inputs, mask)

    def test_exact_solver(self):
        # Two cheap triangles require a subtour cut to connect them.
        dist = np.full((6, 6), 10.0)
        dist[:3, :3] = 1
        dist[3:, 3:] = 1
        np.fill_diagonal(dist, 0)
        edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]
        self.assertEqual(len(cycles(6, edges)), 2)
        route, bound, proven = solve(dist)
        self.assertTrue(proven)
        self.assertTrue(valid(route, 6))
        optimum = min(length(dist, (0, *order))
                      for order in permutations(range(1, 6)))
        self.assertAlmostEqual(length(dist, route), optimum)
        self.assertAlmostEqual(bound, optimum)


if __name__ == '__main__':
    unittest.main()
