#!/usr/bin/env bash
# Poll -1 recordings only. The -2 teacher recordings have RGB alone.
set -eu
cd "$(dirname "$0")"
for ((round=0;round<600;round++)); do
    pending=0
    for case in straight turn static rectangle long texture speed20 speed35 speed60; do
        path="../data/$case-1"
        if [[ ! -f "$path/DONE" ]]; then
            pending=1
            continue
        fi
        if [[ ! -f "results/inertial/$case-1.json" || ! -f "results/stereo/$case-1.json" || "$path/DONE" -nt "results/inertial/$case-1.json" ]]; then
            ./run.sh "$path"
        fi
    done
    if (( !pending )); then exit 0; fi
    sleep 5
done
echo 'Still waiting on input recordings' >&2
exit 1
