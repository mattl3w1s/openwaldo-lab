#!/bin/bash
# Run one speedrun variant: run.sh NAME SEED [train.py options]. Skips finished runs.
set -e
cd "$(dirname "$0")/../.."
name=$1; seed=$2; shift 2
out=runs/141/$name-seed$seed
[ -f "$out/result.json" ] && exit 0
mkdir -p "$out"
{ date; uptime; pmset -g therm; } > "$out/env.txt" 2>&1 || true
.venv/bin/python experiments/006-own-trainer/train.py --data runs/006/data --seed "$seed" \
    --compile --test-bytes 50000 --out "$out" "$@" > "$out/log.txt" 2>&1
uptime >> "$out/env.txt"
