#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${BOLTZMANN_PYTHON:-$HOME/.cache/boltzmann_venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

cmd="${1:---test}"
case "$cmd" in
  --test)
    "$PY" -m unittest discover -s "$ROOT/tests" -p "test_*.py" -v
    ;;
  --all)
    "$PY" "$ROOT/experiments/01_so_kna_validation_and_suncat_derivation.py"
    "$PY" "$ROOT/experiments/02_saa_finite_bandwidth_sabatier_wall.py"
    "$PY" "$ROOT/experiments/03_dks_qed_superheavy_au111_adsorption.py"
    "$PY" "$ROOT/experiments/04_referee_adversarial_audits.py"
    "$PY" "$ROOT/scripts/generate_paper10_figures.py"
    "$PY" -m unittest discover -s "$ROOT/tests" -p "test_*.py" -v
    ;;
  --figures)
    "$PY" "$ROOT/scripts/generate_paper10_figures.py"
    ;;
  *)
    "$PY" "$@"
    ;;
esac
