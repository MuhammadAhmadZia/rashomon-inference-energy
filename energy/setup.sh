#!/usr/bin/env bash
# One-time setup: creates ./venv with the exact library versions used in the Colab run.
set -e
cd "$(dirname "$0")"
PKGS="lightgbm==4.6.0 xgboost==3.4.1 catboost==1.2.10 scikit-learn==1.6.1 pandas==2.2.3 pyarrow scipy ucimlrepo"

pick_python() {
  for p in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$p" >/dev/null 2>&1 && "$p" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)'; then
      echo "$p"; return 0
    fi
  done
  return 1
}

if PY=$(pick_python); then
  echo "Using $($PY --version)"
  if ! $PY -m venv venv; then
    echo "Python's venv module is missing. Install it with:  sudo apt install python3-venv   then run ./setup.sh again."
    exit 1
  fi
  ./venv/bin/pip install -q --upgrade pip
  ./venv/bin/pip install -q $PKGS
elif command -v uv >/dev/null 2>&1; then
  echo "System Python is not 3.10-3.13; using uv to get Python 3.13."
  uv venv --python 3.13 venv
  uv pip install --python venv/bin/python $PKGS
else
  echo "Need Python 3.10-3.13 (the pinned libraries have no wheels for newer Python)."
  echo "Easiest fix: install uv (https://docs.astral.sh/uv/) and run ./setup.sh again; it will fetch Python 3.13."
  exit 1
fi
./venv/bin/python -c "import lightgbm, xgboost, catboost, sklearn, pandas; print('Setup OK:', 'lightgbm', lightgbm.__version__, '| xgboost', xgboost.__version__, '| catboost', catboost.__version__, '| sklearn', sklearn.__version__, '| pandas', pandas.__version__)"
