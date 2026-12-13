#!/usr/bin/env bash
# 一次性巡检：ssh lab-wsl "bash ~/projects/vla-hw3/scripts/status.sh"
PROJ=${PROJ:-$HOME/projects/vla-hw3}; cd "$PROJ" || exit 1
export PATH=$PATH:/usr/lib/wsl/lib
echo "== GPU"; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
echo "== 控制文件"; for f in HOLD STOP; do [ -f queue/$f ] && echo "$f: $(cat queue/$f)"; done
echo "== 进程"; pgrep -af "queue_run.sh|sentinel.py" | cut -c1-120
echo "== 队列 pending=$(ls queue/pending 2>/dev/null | wc -l) done=$(ls queue/done 2>/dev/null | wc -l) failed=$(ls queue/failed 2>/dev/null | wc -l)"
ls queue/running/*.sh 2>/dev/null | xargs -r -n1 basename
echo "== 最近队列事件"; tail -n 5 logs/queue_history.log 2>/dev/null
echo "== 告警"; tail -n 5 logs/ALERT.md 2>/dev/null
echo "== 各 run 最新指标"
for f in $(ls -t results/*/*/train_metrics.csv results/*/*/episodes.csv 2>/dev/null | head -8); do
  n=$(($(wc -l < "$f") - 1)); echo "$f  rows=$n  last: $(tail -n 1 "$f" | cut -c1-120)"
done
job=$(ls queue/running/*.sh 2>/dev/null | head -1 | xargs -r basename | sed 's/\.sh$//')
[ -n "$job" ] && { echo "== 当前任务日志 $job"; tail -n 20 logs/jobs/$job.log | cut -c1-200; }
