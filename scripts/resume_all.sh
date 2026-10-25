#!/bin/bash
# Relaunch every unfinished (resumable) job in its own tmux session. Safe to run repeatedly: finished jobs exit immediately; a session name that already exists is skipped.
cd "$(dirname "$0")/.."; P=$PWD
launch() { name=$1; shift; tmux has-session -t "$name" 2>/dev/null && { echo "skip $name (running)"; return; }; tmux new -d -s "$name" "cd $P; $*"; echo "started $name"; }
# real-image transfer (3 datasets x 9 conditions): models still unfinished
launch rw3 "for m in internvl3_8b llavaov_7b; do scripts/retry.sh 80 results/raw/realworld/log_\$m.txt .venv/bin/python scripts/realworld_marker_transfer.py --model \$m; done"
# fixed-pixel resizing study (V*Bench, TreeBench, COCO-SmallColor)
launch fpx5 "scripts/retry.sh 80 results/raw/realworld_fixedpx/log_qwen3vl_4b.txt .venv/bin/python scripts/realworld_fixedpx_study.py --model qwen3vl_4b"
# InternVL3-8B needs ~16GB contiguous at load: run ONE process for it (two at once OOM at load on the shared GPU)
launch fi_internvl3_8b "scripts/retry.sh 80 results/raw/realworld_fixedpx/log_internvl3_8b.txt .venv/bin/python scripts/realworld_fixedpx_study.py --model internvl3_8b"
for m in qwen25vl_7b; do
  launch fa_$m "scripts/retry.sh 80 results/raw/realworld_fixedpx/log_${m}_a.txt .venv/bin/python scripts/realworld_fixedpx_study.py --model $m --datasets vstarbench,treebench"
  launch fb_$m "scripts/retry.sh 80 results/raw/realworld_fixedpx/log_${m}_b.txt .venv/bin/python scripts/realworld_fixedpx_study.py --model $m --datasets coco_smallcolor"
done
# Mini-o3 baseline (resumes from existing rows; 208 cases total)
launch minio3b "scripts/retry.sh 80 results/minio3_run3.log .venv_minio3/bin/python scripts/minio3_baseline.py"
