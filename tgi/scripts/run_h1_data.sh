#!/usr/bin/env bash
# Train with the 19-joint, mesh-foot H1 supplied in h1_data/h1.xml.
set -euo pipefail
export TGI_H1_PROFILE=h1_data
if [[ $# -eq 0 || $1 == --* ]]; then
    set -- logs/h1_data_24576_b8192_eval5k "$@"
fi
exec bash "$(dirname "$0")/run_h1_supervised.sh" "$@"
