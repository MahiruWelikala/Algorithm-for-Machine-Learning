import os

# Use one numerical thread for comparable timings.
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import csv
import platform
import time
from pathlib import Path

<<<<<<< Updated upstream
=======
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
>>>>>>> Stashed changes
import numpy as np

from dataset import make_data
from model import MLP, Optimizer
<<<<<<< Updated upstream
=======
from routing import (load_distances, length, lower_bound, nearest_neighbor,
                     predict_route, two_opt, valid)
>>>>>>> Stashed changes

RESULTS = Path(__file__).parent / 'results'
EPOCHS = 15
BATCH = 64
LR = 0.01
SEEDS = (11, 22, 33)


def save_csv(name, rows):
    # Save a table with column names.
    with open(RESULTS / name, 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(model, data):
    # Measure agreement with the reference decisions.
    inputs, mask, labels = data
    probs, _ = model.forward(inputs, mask)
    accuracy = 100 * (probs.argmax(axis=1) == labels).mean()
    return accuracy, model.loss(probs, labels)


def nearest_agreement(data):
    # Feature zero is the normalized distance from the current city.
    inputs, mask, labels = data
    distances = np.where(mask, inputs[:, :, 0], np.inf)
    predictions = distances.argmin(axis=1)
    return 100 * (predictions == labels).mean()


def train(name, seed, data):
    # Start each optimizer with the same weights and shuffle seed.
    training, validation, test = data
    inputs, mask, labels = training
    model = MLP(seed)
    optimizer = Optimizer(name, model.params, LR)
    rng = np.random.default_rng(seed + 1000)
    history = []

    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(labels))
        start = time.perf_counter()
        total_loss = 0.0

        # Train on mini-batches and time only the training loop.
        for i in range(0, len(labels), BATCH):
            batch = order[i:i + BATCH]
            loss, grads = model.gradients(inputs[batch], mask[batch], labels[batch])
            optimizer.update(model.params, grads)
            total_loss += loss * len(batch)
        seconds = time.perf_counter() - start

        accuracy, val_loss = evaluate(model, validation)
        history.append(dict(
            optimizer=name, seed=seed, epoch=epoch,
            loss=total_loss / len(labels), accuracy=accuracy,
            val_loss=val_loss, seconds=seconds,
        ))

    test_accuracy, test_loss = evaluate(model, test)
    result = dict(optimizer=name, seed=seed,
                  test_accuracy=test_accuracy, test_loss=test_loss)
    return model, history, result


<<<<<<< Updated upstream
def main():
    # Run the same experiment for every optimizer.
    RESULTS.mkdir(exist_ok=True)
=======
def plot_metric(ax, history, key, title, label):
    # Plot the mean and one population SD across seeds.
    epochs = range(1, EPOCHS + 1)
    for name in Optimizer.names:
        runs = []
        for seed in SEEDS:
            values = [row[key] for row in history
                      if row['optimizer'] == name and row['seed'] == seed]
            runs.append(values)
        mean = np.mean(runs, axis=0)
        sd = np.std(runs, axis=0)
        line, = ax.plot(epochs, mean, label=name)
        ax.fill_between(epochs, mean - sd, mean + sd,
                        color=line.get_color(), alpha=0.12)

    ax.set(title=title, xlabel='Epoch', ylabel=label, xlim=(1, EPOCHS))
    ax.grid(alpha=0.2)
    ax.legend(ncol=2, fontsize=9)


def charts(history):
    # Save individual charts and a combined comparison.
    metrics = [
        ('accuracy', 'Validation Accuracy vs. Epochs', 'Accuracy (%)'),
        ('loss', 'Training Loss vs. Epochs', 'Cross-entropy'),
        ('seconds', 'Training Time vs. Epochs', 'Seconds per epoch'),
    ]
    for key, title, label in metrics:
        fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
        plot_metric(ax, history, key, title, label)
        fig.savefig(RESULTS / f'{key}.png', dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    for ax, (key, title, label) in zip(axes, metrics[:2]):
        plot_metric(ax, history, key, title, label)
    fig.suptitle('Optimizer comparison | Mean and SD across three seeds')
    fig.savefig(RESULTS / 'comparison.png', dpi=160)
    plt.close(fig)


def route_results(dist, names, models):
    # Compare raw and improved tours from every starting city.
    rows = []
    best_cost = np.inf
    best_method = None
    best_route = None

    for name, model in [('Nearest neighbor', None), *models.items()]:
        before = []
        after = []
        start_time = time.perf_counter()
        for start in range(len(dist)):
            if model is None:
                raw = nearest_neighbor(dist, start)
            else:
                raw = predict_route(model, dist, start)
            improved = two_opt(dist, raw)

            raw_cost = length(dist, raw)
            improved_cost = length(dist, improved)
            assert valid(raw, len(dist))
            assert valid(improved, len(dist))
            assert improved_cost <= raw_cost + 1e-7
            before.append(raw_cost)
            after.append(improved_cost)
            if improved_cost < best_cost:
                best_cost = improved_cost
                best_method = name
                best_route = improved

        rows.append(dict(
            method=name, raw_city0=before[0], improved_city0=after[0],
            raw_mean=np.mean(before), raw_best=min(before),
            improved_mean=np.mean(after), improved_best=min(after),
            seconds=time.perf_counter() - start_time,
        ))

    # Rotate the shortest tour to City_0 and close the loop.
    start = int(np.flatnonzero(best_route == 0)[0])
    best_route = np.roll(best_route, -start)
    closed = np.r_[best_route, best_route[0]]
    legs = []
    for i, city in enumerate(closed):
        leg = 0 if i == 0 else dist[closed[i - 1], city]
        legs.append(dict(step=i, city=names[city], leg_distance=leg))
    save_csv('routes.csv', rows)
    save_csv('best_route.csv', legs)

    bound = lower_bound(dist)
    gap = (best_cost / bound - 1) * 100 if bound > 0 else np.nan
    print(f'\nBest route: {best_method} + 2-opt | distance: {best_cost:.2f}')
    print(f'One-tree lower bound: {bound:.2f} | upper gap: {gap:.2f}%')
    print(f'Valid: {valid(best_route, len(dist))} | cities: {len(best_route)} '
          f'| closed: {closed[0] == closed[-1]}')
    for i in range(0, len(closed), 10):
        print(' -> '.join(names[city] for city in closed[i:i + 10]))
    return rows


def runtime(models, data):
    # Time inference on 100,000 repeated test decisions.
    inputs, mask, _ = data
    indices = np.arange(100_000) % len(inputs)
    rows = []
    for name, model in models.items():
        start = time.perf_counter()
        count = 0
        for i in range(0, len(indices), 256):
            batch = indices[i:i + 256]
            probs, _ = model.forward(inputs[batch], mask[batch])
            count += len(probs.argmax(axis=1))
        seconds = time.perf_counter() - start
        rows.append(dict(optimizer=name, records=count, seconds=seconds))
        print(f'{name:10} | {count:,} decision records | {seconds:.4f} s')
    save_csv('runtime.csv', rows)


def print_summary(history, summary, baseline, routes):
    # Summarize optimizer results across the three seeds.
    print('\nOptimizer benchmark (mean ± population SD across 3 seeds)')
    print(f'{"Method":<18} {"Test accuracy (%)":>19} '
          f'{"Final train loss":>19} {"ms/epoch":>19}')
    print('-' * 78)
    print(f'{"Nearest neighbor":<18} {baseline:>19.2f} {"--":>19} {"--":>19}')
    for name in Optimizer.names:
        tests = [row['test_accuracy'] for row in summary if row['optimizer'] == name]
        runs = [row for row in history if row['optimizer'] == name]
        losses = [row['loss'] for row in runs if row['epoch'] == EPOCHS]
        times = []
        for seed in SEEDS:
            seconds = [row['seconds'] for row in runs if row['seed'] == seed]
            times.append(1000 * np.mean(seconds))
        columns = []
        for values in (tests, losses, times):
            columns.append(f'{np.mean(values):.3f} ± {np.std(values):.3f}')
        print(f'{name:<18} ' + ' '.join(f'{column:>19}' for column in columns))
    print('Nearest neighbor: test agreement only; no training or seed variation.')

    # Compare route lengths separately from classification accuracy.
    print('\nRoute comparison (100 starts, MLP seed 11; lower is better)')
    print(f'{"Method":<18} {"Raw mean":>10} {"Raw best":>10} '
          f'{"2-opt mean":>11} {"2-opt best":>11} {"Raw gain":>10}')
    print('-' * 75)
    baseline_mean = routes[0]['raw_mean']
    for row in routes:
        gain = 100 * (1 - row['raw_mean'] / baseline_mean) if baseline_mean else 0
        print(f'{row["method"]:<18} {row["raw_mean"]:>10.2f} '
              f'{row["raw_best"]:>10.2f} {row["improved_mean"]:>11.2f} '
              f'{row["improved_best"]:>11.2f} {gain:>9.2f}%')
    print('Raw gain: percentage reduction in mean distance versus nearest neighbor.')


def main():
    # Run the same experiment for every optimizer.
    RESULTS.mkdir(exist_ok=True)
    names, dist = load_distances()
>>>>>>> Stashed changes
    data = make_data()
    print(f'Python {platform.python_version()} | NumPy {np.__version__} '
          f'| {platform.machine()}')
    print('Train / validation / test records:', *(len(part[2]) for part in data))
    history = []
    summary = []
<<<<<<< Updated upstream
=======
    models = {}
>>>>>>> Stashed changes

    for offset, seed in enumerate(SEEDS):
        # Rotate optimizer order to reduce timing order effects.
        order = Optimizer.names[offset:] + Optimizer.names[:offset]
        for name in order:
<<<<<<< Updated upstream
            _, run, test = train(name, seed, data)
=======
            model, run, test = train(name, seed, data)
>>>>>>> Stashed changes
            history.extend(run)
            summary.append(test)
            seconds = sum(row['seconds'] for row in run)
            print(f'{name:10} seed {seed}: test {test["test_accuracy"]:.2f}% | '
                  f'final loss {run[-1]["loss"]:.4f} | {seconds:.3f} s', flush=True)
<<<<<<< Updated upstream

    save_csv('history.csv', history)
    save_csv('test.csv', summary)
    baseline = nearest_agreement(data[2])
    print(f'Nearest neighbor test agreement: {baseline:.2f}%')
=======
            if seed == SEEDS[0]:
                models[name] = model

    save_csv('history.csv', history)
    save_csv('test.csv', summary)
    charts(history)
    routes = route_results(dist, names, models)
    print('\nInference scale check (repeated test records, not cities):')
    runtime(models, data[2])
    baseline = nearest_agreement(data[2])
    print_summary(history, summary, baseline, routes)
>>>>>>> Stashed changes


if __name__ == '__main__':
    main()
