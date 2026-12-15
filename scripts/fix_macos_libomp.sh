#!/usr/bin/env bash
# Make XGBoost find an OpenMP runtime on macOS without Homebrew.
#
# XGBoost's wheel looks for libomp.dylib only in /opt/homebrew/opt/libomp/lib.
# scikit-learn's wheel ships its own libomp.dylib, so this adds an rpath
# from libxgboost.dylib to that copy and ad-hoc re-signs the library
# (required on Apple Silicon after editing a binary).
#
# Only touches the virtualenv. Re-run after reinstalling xgboost.
# The proper fix is `brew install libomp`, which makes this unnecessary.
#
# Usage: scripts/fix_macos_libomp.sh [path/to/python]
set -euo pipefail

PY="${1:-.venv/bin/python}"
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
XGB_LIB="$SITE/xgboost/lib/libxgboost.dylib"
OMP_DIR="$SITE/sklearn/.dylibs"

[[ "$(uname)" == "Darwin" ]] || { echo "Not macOS; nothing to do."; exit 0; }
[[ -f "$XGB_LIB" ]] || { echo "xgboost not installed at $XGB_LIB"; exit 1; }
[[ -f "$OMP_DIR/libomp.dylib" ]] || { echo "scikit-learn's libomp not found in $OMP_DIR"; exit 1; }

RPATH="@loader_path/../../sklearn/.dylibs"
if otool -l "$XGB_LIB" | grep -q "$RPATH"; then
  echo "rpath already present."
else
  install_name_tool -add_rpath "$RPATH" "$XGB_LIB"
  codesign --force --sign - "$XGB_LIB"
  echo "Added rpath $RPATH to libxgboost.dylib and re-signed it."
fi

"$PY" -c "import xgboost; print('xgboost', xgboost.__version__, 'imports OK')"
