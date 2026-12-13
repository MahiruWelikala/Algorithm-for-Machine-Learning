# PUSL2099 — Intelligent Routing & Decision System

Pure-NumPy shared candidate-scoring MLP (`6 -> 16 -> 1`) with five hand-written optimizers (SGD, Momentum, Adam, RMSprop, AdaGrad), nearest-neighbour + 2-opt baselines, a 1-tree lower bound, and an independent SciPy MILP exact TSP verifier for the supplied 100-city symmetric distance matrix.

## Setup

Requires Python 3.10+ (`numpy`, `matplotlib`, `scipy`). From inside `routing_project/`:

```bash
python -m pip install -r requirements.txt
```

## Run Commands

```bash
# Run all 8 automated unit tests (matrix, finite-difference gradients, 5 optimizers, tours, exact cuts)
python -m unittest -v test_project

# Run the exact MILP TSP optimality verifier (proves optimal tour length 793.55)
python exact.py

# Run the full 3-seed optimizer benchmark, 100-start route comparison, 100k inference timer, and charts
python main.py
```

## Project Layout

- `routing.py` — Matrix loader/validator, cyclic tour length, nearest neighbour, vectorized 2-opt, 6 candidate features, MLP rollout, and 1-tree lower bound.
- `dataset.py` — Leak-free synthetic Euclidean graph generator and 2-opt reference decision extractor (24 train / 4 validation / 4 test graphs, seed 2026).
- `model.py` — Pure-NumPy `float64` shared MLP (`129` parameters, masked softmax, analytical backpropagation) and five optimizers (`SGD`, `Momentum`, `Adam`, `RMSprop`, `AdaGrad`).
- `main.py` — Controlled 3-seed benchmark (`SEEDS=(11, 22, 33)`, `EPOCHS=15`, `BATCH=64`, `LR=0.01`), 100-start unseen route evaluation, 100,000-record repeated inference check, and Matplotlib chart generation.
- `exact.py` — Independent SciPy HiGHS MILP solver with iterative subtour elimination cuts.
- `test_project.py` — 8-test `unittest` suite covering matrix invariants, central finite-difference gradients, two-step optimizer checks, brute-force small tours, edge masks, and subtour-cut enforcement.
- `data/tsp_data_100_distance_matrix.csv` — Supplied 100x100 symmetric distance matrix.
- `results/` — Verified Windows (`Python 3.14.7 | NumPy 2.5.5 | AMD64`) benchmark CSVs and charts matching `PUSL2099_Project_Report.pdf`.
- `AI_use_log.txt` — Verbatim 18-entry AI tool use log (10 chats, Assisted Work A2–A3, A5–A11) matching Appendix C of the report.
