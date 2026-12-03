#!/bin/bash
# Locomotion validation of an exported checkpoint in its matching robot environment (Watch Your Step: 13 terrains at difficulty 0.5,
# Isaac Lab 3, PhysX), with fpm/scripts/validate_locomotion.py. A quick check: 1100 steps with the startup randomization on,
# so not comparable with the README's results, which use the full protocol (README, Evaluation).
# Usage: scripts/isaac_eval.sh logs/<run>/export_<it>/model_<it>.pt [num_envs] [device]
#   device cpu (default): CPU PhysX, about 0.25 GB of GPU memory next to training (260 envs, about 3 min); cuda:0 for big runs
set -eo pipefail
PY=${TGI_PYTHON:-python}
CK=$(realpath "$1"); N=${2:-260}; DEV=${3:-cpu}
FPM_REPO=$($PY -c "import fpm, os; print(os.path.dirname(os.path.dirname(os.path.dirname(fpm.__file__))))") || exit 1  # fpm project root
TASK=$("$PY" -c 'import json, pathlib, sys; p=pathlib.Path(sys.argv[1]).parent/"exported"/"deploy.json"; name=json.loads(p.read_text()).get("robot","g1") if p.is_file() else "g1"; print(f"FPM-{name.upper()}-Validate-Locomotion-v0")' "$CK")
cd "$FPM_REPO" || exit 1
[ "$DEV" = cpu ] && export FPM_PHYSX_SMALL=1
FPM_PHYSICS=physx OMNI_KIT_ACCEPT_EULA=YES PYTHONHASHSEED=0 $PY scripts/validate_locomotion.py --headless \
  --task "$TASK" --device "$DEV" --num_envs "$N" --num_steps 1100 --checkpoint "$CK" 2>&1 | grep -A19 "^terrain "
