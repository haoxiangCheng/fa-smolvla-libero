#!/usr/bin/env bash
# bash scripts/wait_queue.sh [任务名中缀或 ALL] [最长等待秒数，上限 3300]
# 退出码 0 完成，2 超时，3 收到 STOP，4 调度器已退出。
PROJ=${PROJ:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$PROJ" || exit 4
RUNNER_RE=${RUNNER_RE:-'^bash scripts/(queue_run|prun)[.]sh'}
TARGET=${1:-ALL}; MAX=${2:-3300}; [ "$MAX" -gt 3300 ] && MAX=3300; t0=$(date +%s)
match() { if [ "$TARGET" = ALL ]; then ls queue/pending/*.sh queue/running/*.sh 2>/dev/null; \
          else ls queue/pending/*_"$TARGET"_*.sh queue/running/*_"$TARGET"_*.sh 2>/dev/null; fi; }
summary() {
  echo "== 剩余目标任务：$(match | wc -l)"; match | sed 's#.*/#  #'
  echo "== 最近队列事件"; tail -n 8 logs/queue_history.log 2>/dev/null || true
  echo "== 失败任务"; ls queue/failed 2>/dev/null | sed 's/^/  /'
  echo "== 告警"; tail -n 5 logs/sentinel.log 2>/dev/null | grep -E 'WARN|STOP' || true
}
while true; do
  if [ -f queue/STOP ]; then echo "STOP: $(cat queue/STOP)"; summary; exit 3; fi
  if ! pgrep -f "$RUNNER_RE" >/dev/null; then echo "调度器进程不在（RUNNER_RE=$RUNNER_RE）"; summary; exit 4; fi
  if [ -z "$(match)" ]; then echo "目标 $TARGET 已全部结束"; summary; exit 0; fi
  if [ $(( $(date +%s) - t0 )) -ge "$MAX" ]; then echo "等待超时（${MAX}s），任务仍在跑"; summary; exit 2; fi
  sleep 60
done
