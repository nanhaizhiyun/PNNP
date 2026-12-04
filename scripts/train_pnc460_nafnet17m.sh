#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
V="${1:?usage: $0 <17M|17M_nores> [gpu]}"
GPU_ID="${2:-0}"
python3 trainer_PNNP_SID.py -f runfiles/PNC460/PNNP_on_RawGT_NAFNet${V}_stage1.yml --mode train --gpu "${GPU_ID}"
python3 trainer_PNNP_SID.py -f runfiles/PNC460/PNNP_on_RawGT_NAFNet${V}_stage2.yml --mode train --gpu "${GPU_ID}"
