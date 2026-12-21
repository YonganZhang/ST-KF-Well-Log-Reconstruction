#!/usr/bin/env bash
# 守护训练队列：队列进程被系统内存保护杀掉时自动清理未完成的运行并续跑。用法: scripts/watch_queue.sh <jobs.txt> <gpus> <log>
JOBS=$1; GPUS=$2; LOG=$3
cd "$(dirname "$0")/.."
while true; do
  if [ -f "$LOG" ] && grep -q "ALL DONE" "$LOG"; then echo "done $(date +%T)"; break; fi
  PID=$(cat "$LOG.pid" 2>/dev/null)
  if [ -z "$PID" ] || ! kill -0 "$PID" 2>/dev/null; then
    for t in $(grep -o -- '--tag [^ ]*' "$JOBS" | awk '{print $2}'); do
      [ -d "runs/$t" ] && [ ! -f "runs/$t/meta.json" ] && rm -rf "runs/$t"
    done
    echo "launch $(date +%T)"
    nohup .venv/bin/python scripts/run_queue.py "$JOBS" --gpus "$GPUS" --per-gpu 1 > "$LOG" 2>&1 &
    echo $! > "$LOG.pid"
  fi
  sleep 60
done
