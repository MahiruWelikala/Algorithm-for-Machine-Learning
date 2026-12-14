# PUSL2099 — Intelligent Routing & Decision System

Pure-NumPy shared candidate-scoring MLP (`6 -> 16 -> 1`) with five hand-written optimizers (SGD, Momentum, Adam, RMSprop, AdaGrad), nearest-neighbour + 2-opt baselines, a 1-tree lower bound, and an independent SciPy MILP exact TSP verifier for the supplied 100-city symmetric distance matrix.

## Setup

Requires Python 3.10+ (`numpy`, `matplotlib`, `scipy`). From inside `routing_project/`:

```bash
python -m pip install -r requirements.txt
```

## Run the tests and experiments

The PDF uses the supplied Windows results. To keep those files, run the commands in a copy of the folder. `exact.py` saves the certified route and `main.py` regenerates the benchmark tables and figures. Execution times vary by computer.

```bash
# Run all 8 automated unit tests (matrix, finite-difference gradients, 5 optimizers, tours, exact cuts)
python -m unittest -v test_project

# Run the exact MILP TSP optimality verifier (proves optimal tour length 793.55)
python exact.py

# Run the full 3-seed optimizer benchmark, 100-start route comparison, 100k inference timer, and charts
python main.py
```

## Project files

- `routing.py` — Matrix loader/validator, cyclic tour length, nearest neighbour, vectorized 2-opt, 6 candidate features, MLP rollout, and 1-tree lower bound.
- `dataset.py` — Leak-free synthetic Euclidean graph generator and 2-opt reference decision extractor (24 train / 4 validation / 4 test graphs, seed 2026).
- `model.py` — Pure-NumPy `float64` shared MLP (`129` parameters, masked softmax, analytical backpropagation) and five optimizers (`SGD`, `Momentum`, `Adam`, `RMSprop`, `AdaGrad`).
- `main.py` — Controlled 3-seed benchmark (`SEEDS=(11, 22, 33)`, `EPOCHS=15`, `BATCH=64`, `LR=0.01`), 100-start unseen route evaluation, 100,000-record repeated inference check, and Matplotlib chart generation.
- `exact.py` — Independent SciPy HiGHS MILP solver with iterative subtour elimination cuts.
- `test_project.py` — 8-test `unittest` suite covering matrix invariants, central finite-difference gradients, two-step optimizer checks, brute-force small tours, edge masks, and subtour-cut enforcement.
- `data/tsp_data_100_distance_matrix.csv` — Supplied 100x100 symmetric distance matrix.
- `results/` — Verified Windows (`Python 3.14.7 | NumPy 2.5.5 | AMD64`) benchmark CSVs and charts matching `PUSL2099_Project_Report.pdf`.
- `AI_use_log.txt` — The 18 original exchanges reproduced in Appendix C. The category labels within the entries describe the choices at the time. The declaration on pages 62–63 covers A1–A11 and P1.

## Check the reported results

- `results/test.csv` and `results/history.csv` give the test agreement and convergence by seed on page 37. A run first crosses the loss threshold when its training loss falls below 0.600. Table 11 uses the average loss at each epoch.
- `results/routes.csv` gives the 100-start comparison in Table 12. The signed raw change is relative to the nearest-neighbour mean. The gap compares each best improved tour with the optimum of 793.55.
- `results/best_route.csv` records the best heuristic tour of 799.65. `results/exact_route.csv` records the certified tour of 793.55 in Appendix B2. Both include the return to City_0.
- `results/runtime.csv` records inference time on 100,000 repeated decisions from the test split. Each graph has 100 cities.
