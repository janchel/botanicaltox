#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# CRABLOX — launcher
#
# Production default: starts GUNICORN, which handles long training requests.
#   ./run.sh                      → gunicorn on 0.0.0.0:5001 (2 workers, 300s timeout)
#   ./run.sh dev                  → Flask dev server (hot reload, single user)
#
# Overrides:
#   PORT=8080 ./run.sh            → change port
#   WEB_CONCURRENCY=2 ./run.sh    → change worker count (default 2; on a
#                                   1-vCPU host leave this at 1–2)
#   GUNICORN_TIMEOUT=600 ./run.sh → change request timeout (default 300s)
#
# Training is CPU/RAM bound and runs in a background thread, so also tune:
#   CRABLOX_TRAIN_JOBS=1          → sklearn parallelism (auto-clamped to cores)
#   CRABLOX_DESC_BATCH_SIZE=1000  → RDKit batch size (lower = less peak RAM)
#   CRABLOX_TUNE_MAX_ROWS=100000 → subsample cap for hyper-param search
#                                  (default: 20000 on <=2 cores, else 100000)
#   CRABLOX_Y_SCRAMBLES=20 / CRABLOX_PERMUTATIONS=200 /
#   CRABLOX_BOOTSTRAPS=500 / CRABLOX_REPEATS=20 → robustness-check sizes
# ─────────────────────────────────────────────────────────────────────────────
set -e
cd "$(dirname "$0")"

PY=python3
CONDA_PY="$HOME/miniforge3/envs/crablox/bin/python"
if [ -x "$CONDA_PY" ]; then
    PY="$CONDA_PY"
    echo "Using conda environment: crablox (RDKit $($PY -c 'import rdkit;print(rdkit.__version__)'))"
elif [ -x venv/bin/python ]; then
    PY=venv/bin/python
    echo "Using project virtual environment: venv/"
fi

PORT="${PORT:-5001}"
WORKERS="${WEB_CONCURRENCY:-2}"
TIMEOUT="${GUNICORN_TIMEOUT:-300}"
MAX_REQUESTS="${GUNICORN_MAX_REQUESTS:-2000}"
MAX_REQUESTS_JITTER="${GUNICORN_MAX_REQUESTS_JITTER:-200}"

if [ "$1" = "dev" ]; then
    echo "Starting CRABLOX (dev server) on http://localhost:$PORT ..."
    exec "$PY" app.py
fi

echo "Starting CRABLOX (gunicorn) on 0.0.0.0:$PORT (workers=$WORKERS, timeout=${TIMEOUT}s) ..."
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
exec "$PY" -m gunicorn \
    --workers "$WORKERS" \
    --timeout "$TIMEOUT" \
    --graceful-timeout 30 \
    --max-requests "$MAX_REQUESTS" \
    --max-requests-jitter "$MAX_REQUESTS_JITTER" \
    --bind "0.0.0.0:$PORT" \
    app:app
