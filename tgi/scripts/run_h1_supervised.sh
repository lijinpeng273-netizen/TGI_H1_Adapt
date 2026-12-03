#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
root="$(cd .. && pwd)"
py="${TGI_PYTHON:-/home/ubuntu/miniconda3/envs/tgi/bin/python}"
run="$1"
shift
mkdir -p "$run"
run="$(realpath "$run")"
exec 9>"$run/training.lock"
flock -n 9
printf '%s\n' "$$" > "$run/training.pid"

export PYTHONPATH="$PWD/src:$root/fpm/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export FPM_PHYSICS=newton
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export OMNI_KIT_ACCEPT_EULA=YES
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

resume=()
if [[ -f "$run/last.pt" ]]; then
    resume=(--resume "$run/last.pt")
elif [[ -f "$run/train_log.csv" ]]; then
    printf 'Existing run has no recovery checkpoint. Use a new run directory.\n' >&2
    exit 1
fi

exec "$py" -u scripts/train.py --robot h1 --log_dir "$run" \
    --num_envs 24576 --vram_gb 44 --wm_batch 8192 --pi_batch 8192 --iterations 100000 \
    --ckpt_every 1000 --eval_every 0 --quick_every 0 --supervise_every 5000 \
    "${resume[@]}" "$@" >> "$run/raw.log" 2>&1
