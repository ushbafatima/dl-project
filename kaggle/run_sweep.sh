#!/usr/bin/env bash
# run inside a kaggle notebook cell with gpu enabled:
#   !git clone -b <branch> https://github.com/ushbafatima/dl-project.git
#   !bash dl-project/kaggle/run_sweep.sh full transformer_nsf cnn_nsf
# arguments: dataset config name, then one or more experiment config names.
# outputs land in /kaggle/working/runs, so "save version" keeps them.
set -euo pipefail

cd "$(dirname "$0")/.."
pip install -q -e . zuko

DATA_NAME="$1"; shift
DATA_DIR="/kaggle/working/sims/${DATA_NAME}"
if [ ! -f "${DATA_DIR}/stats.json" ]; then
  python scripts/generate_data.py --config "configs/data/${DATA_NAME}.json" --out "${DATA_DIR}"
fi

for EXP in "$@"; do
  OUT="/kaggle/working/runs/${EXP}"
  # max_minutes keeps each run inside the 12 hour session, rerun with --resume to continue
  python scripts/train.py --config "configs/experiments/${EXP}.json" --data-dir "${DATA_DIR}" \
    --out "${OUT}" --resume --set max_minutes=${MAX_MINUTES:-600}
  python scripts/evaluate.py --run "${OUT}" --data-dir "${DATA_DIR}"
done
