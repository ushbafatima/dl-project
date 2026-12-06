#!/usr/bin/env bash
# train and evaluate experiments on a kaggle gpu. normally started by scripts/kaggle_run.py,
# or by hand in a notebook cell:
#   !git clone -b <branch> https://github.com/ushbafatima/dl-project.git
#   !bash dl-project/kaggle/run_sweep.sh small transformer_nsf cnn_nsf
# arguments: dataset config name, then one or more experiment config names.
# results go to $OUT_ROOT (default /kaggle/working/runs, kept as notebook output), data to /tmp.
# on colab: OUT_ROOT=/content/runs bash kaggle/run_sweep.sh small cnn_nsf
set -euo pipefail

cd "$(dirname "$0")/.."
pip install -q -e . zuko

DATA_NAME="$1"; shift
DATA_DIR="/tmp/sims/${DATA_NAME}"
if [ ! -f "${DATA_DIR}/stats.json" ]; then
  python scripts/generate_data.py --config "configs/data/${DATA_NAME}.json" --out "${DATA_DIR}"
fi

for EXP in "$@"; do
  OUT="${OUT_ROOT:-/kaggle/working/runs}/${EXP}"
  # max_minutes keeps each run inside the 12 hour session, rerun with --resume to continue
  python scripts/train.py --config "configs/experiments/${EXP}.json" --data-dir "${DATA_DIR}" \
    --out "${OUT}" --resume --set max_minutes=${MAX_MINUTES:-600}
  # one process per split: gpu memory is fully released between splits
  rm -rf "${OUT}/samples" "${OUT}/metrics.json"
  for SPLIT in $(python -c "from cuspcore.evaluation.split_report import TEST_SPLITS; print(*TEST_SPLITS)"); do
    python scripts/evaluate.py --run "${OUT}" --data-dir "${DATA_DIR}" --splits "${SPLIT}"
  done
  # sample caches are large, metrics and figures are enough to download
  rm -rf "${OUT}/samples" "${OUT}/last.pt"
done
