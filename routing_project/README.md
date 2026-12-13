# PUSL2099 – Intelligent Routing and Decision System

## Setup

Use Python 3.10 or later. From this folder:

```bash
python -m pip install -r requirements.txt
```

`data/` contains the supplied 100-city distance matrix.
`routing.py` loads and validates the matrix and checks tour length and validity.

Nearest neighbor builds a tour; 2-opt improves it. The routing module
also provides six candidate features and a lower bound.
