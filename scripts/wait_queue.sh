#!/usr/bin/env bash
# 阻塞等待队列任务结束，供主控会话后台调用（只在结束时返回一次，不占上下文）。
# 用法：bash scripts/wait_queue.sh [任务名前缀|ALL] [最长秒数，默认且上限 3300：唤醒间隔 <1h，命中 1h 提示缓存]
#   前缀例：E0 匹配 *_E0_*；ALL 表示等 pending 与 running 全空。
# 退出码：0 目标任务全部结束；2 超时仍在跑（重新调用即可续等）；3 队列出现 STOP；4 队列进程不在。
PROJ=${PROJ:-$HOME/projects/vla-hw3}; cd "$PROJ"
TARGET=${1:-ALL}; MAX=${2:-3300}; [ "$MAX" -gt 3300 ] && MAX=3300; t0=$(date +%s)
match() { if [ "$TARGET" = ALL ]; then ls queue/pending/*.sh queue/running/*.sh 2>/dev/null; \
          else ls queue/pending/*_"$TARGET"_*.sh queue/running/*_"$TARGET"_*.sh 2>/dev/null; fi; }
summary() {
  echo "== 剩余目标任务：$(match | wc -l)"; match | sed 's#.*/#  #'
  echo "== 最近队列事件"; tail -n 8 logs/queue_history.log 2>/dev/null
  echo "== 失败任务"; ls queue/failed 2>/dev/null | sed 's/^/  /'
  echo "== 告警"; tail -n 5 logs/sentinel.log 2>/dev/null | grep -E 'WARN|STOP' || true
}
while true; do
  if [ -f queue/STOP ]; then echo "STOP: $(cat queue/STOP)"; summary; exit 3; fi
  if ! pgrep -f '^bash scripts/queue_run.sh' >/dev/null; then echo "队列进程不在"; summary; exit 4; fi
  if [ -z "$(match)" ]; then echo "目标 $TARGET 已全部结束"; summary; exit 0; fi
  if [ $(( $(date +%s) - t0 )) -ge "$MAX" ]; then echo "等待超时（${MAX}s），任务仍在跑"; summary; exit 2; fi
  sleep 60
done
