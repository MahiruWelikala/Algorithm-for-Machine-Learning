# PUSL2099 – Intelligent Routing and Decision System

A NumPy MLP routing system comparing five training optimizers, nearest-neighbor and 2-opt heuristics, and an independent exact TSP verifier on a 100-city distance matrix.

## Run

Use Python 3.10 or later. From this folder:

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_project
python main.py
python exact.py
```

`main.py` trains five optimizers, three seeds each, and compares route construction with nearest neighbor. `exact.py` is a separate optional certificate using SciPy MILP; it does not train the MLP. It stops after about 45 seconds if no proof is found. The saved run did prove optimality. The output is a closed 100-city tour; distances have no specified physical unit.

## Files

- `routing.py` — distance validation, features, route construction, 2-opt and lower bound.
- `dataset.py` — purely synthetic graphs and teacher labels.
- `model.py` — NumPy MLP, backpropagation, five optimizers.
- `main.py` — controlled benchmark, figures and route evaluation.
- `exact.py` — exact TSP verification (separate from ML).
- `test_project.py` — numerical gradient, optimizer, input and route tests.
- `data/` — unchanged supplied matrix.
- `results/` — measured outputs, CSV tables and charts.

## Results

- `history.csv`: each seed, optimizer and epoch, validation accuracy/loss and training-only seconds.
- `test.csv`: final held-out synthetic test accuracy and loss.
- `routes.csv`: raw and 2-opt lengths for all 100 starts (seed 11).
- `best_route.csv`: best heuristic route, 799.65; `exact_route.csv`: certified optimum, 793.55.
- `runtime.csv`: repeated 100,000 decision-record inference check, not 100,000 cities.
- `run.txt`, `tests.txt`, `exact.txt`: console logs from the current run.
- `accuracy.png`, `loss.png`, `seconds.png`, `comparison.png`: mean and population SD across three seeds.
- `*_terminal.png`: screenshots of the current console logs displayed in a terminal.

All five optimizers use float64 weights, identical initialization and identical batch permutations within each seed. The terminal benchmark includes nearest-neighbor agreement on the same test decisions, and mean ± population SD for each optimizer. Timing SD is calculated across the three run-level mean epoch times. Training uses 24 purely synthetic 100-city graphs, with 4 separate synthetic graphs for validation and 4 for test (generation seed 2026). The supplied 100-city matrix is a completely unseen target evaluation case for the trained models: no target graph or subgraph enters training, validation or synthetic testing, so there is zero target-to-training data leakage in this pipeline. The target matrix is used only for routing evaluation, exact verification and standalone correctness tests. Accuracy means agreement with a heuristic teacher, not global-optimal route accuracy. The exact verifier supplies the independent optimum for the target case. The comparison is for the shared learning rate 0.01, not individually tuned optimizers.
