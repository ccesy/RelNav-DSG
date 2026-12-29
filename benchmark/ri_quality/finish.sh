#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
bash pct.sh "$1"
python3 -B report.py "$1" "$2"
