#!/usr/bin/env bash
# One-command setup: virtualenv, dependencies, macOS OpenMP fix, data, models.
#
# Usage:
#   scripts/setup.sh              # synthetic data + model, and Berka if downloadable
#   scripts/setup.sh --no-berka   # skip the Berka download and model
#
# Override the interpreter with PYTHON=/path/to/python3.12 scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

WITH_BERKA=1
[[ "${1:-}" == "--no-berka" ]] && WITH_BERKA=0

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  for candidate in python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1 &&
       "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
      PYTHON="$candidate"; break
    fi
  done
fi
[[ -n "$PYTHON" ]] || { echo "Need Python 3.10+ (set PYTHON=...)"; exit 1; }
echo "==> Using $("$PYTHON" --version)"

[[ -d .venv ]] || "$PYTHON" -m venv .venv
PY=.venv/bin/python
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q -r requirements.txt

# XGBoost needs an OpenMP runtime. Without Homebrew's libomp, point it at
# the copy bundled with scikit-learn.
if [[ "$(uname)" == "Darwin" ]] && ! "$PY" -c "import xgboost" >/dev/null 2>&1; then
  echo "==> XGBoost cannot find libomp; applying scripts/fix_macos_libomp.sh"
  scripts/fix_macos_libomp.sh "$PY"
fi

echo "==> Synthetic data and model"
"$PY" data/generate_synthetic_data.py
"$PY" -W ignore -m src.train_model

if [[ "$WITH_BERKA" == 1 ]]; then
  echo "==> Berka real-loan data and model"
  if "$PY" -m src.berka download; then
    "$PY" -W ignore -m src.train_model --dataset berka
  else
    echo "    Berka download failed; skipping. Retry later with: $PY -m src.berka download"
  fi
fi

echo
echo "Done. Start the UI with:  .venv/bin/streamlit run ui/app.py"
