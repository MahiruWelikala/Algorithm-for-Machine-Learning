import os

# Use one numerical thread for comparable timings.
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import csv
import platform
import time
from pathlib import Path

import numpy as np

from dataset import make_data
from model import MLP, Optimizer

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


def main():
    # Run the same experiment for every optimizer.
    RESULTS.mkdir(exist_ok=True)
    data = make_data()
    print(f'Python {platform.python_version()} | NumPy {np.__version__} '
          f'| {platform.machine()}')
    print('Train / validation / test records:', *(len(part[2]) for part in data))
    history = []
    summary = []

    for offset, seed in enumerate(SEEDS):
        # Rotate optimizer order to reduce timing order effects.
        order = Optimizer.names[offset:] + Optimizer.names[:offset]
        for name in order:
            _, run, test = train(name, seed, data)
            history.extend(run)
            summary.append(test)
            seconds = sum(row['seconds'] for row in run)
            print(f'{name:10} seed {seed}: test {test["test_accuracy"]:.2f}% | '
                  f'final loss {run[-1]["loss"]:.4f} | {seconds:.3f} s', flush=True)

    save_csv('history.csv', history)
    save_csv('test.csv', summary)
    baseline = nearest_agreement(data[2])
    print(f'Nearest neighbor test agreement: {baseline:.2f}%')


if __name__ == '__main__':
    main()
