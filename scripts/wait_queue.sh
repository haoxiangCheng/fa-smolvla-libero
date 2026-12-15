#!/usr/bin/env bash
# agent-handoff kit：阻塞等待远端队列任务结束，供主控会话后台调用（只在结束时返回一次，不占上下文）。
# 放到远端 <项目根>/scripts/wait_queue.sh（LF 换行）。调用：ssh <主机> "bash <项目根>/scripts/wait_queue.sh <中缀|ALL> 3300"
# 参数：任务名中缀（E0 匹配 *_E0_*）或 ALL（等 pending 与 running 全空）；最长秒数，默认且上限 3300，
#       保证唤醒间隔 <1h、命中 1h 提示缓存。
# 退出码：0 目标任务全部结束；2 超时仍在跑（再调用一次续等）；3 队列出现 STOP；4 调度器进程不在。
# 队列契约：<项目根>/queue/{pending,running,done,failed}/ 放任务 .sh；queue/STOP 存在即停；
#           调度器命令行匹配 RUNNER_RE（默认 queue_run.sh 串行或 prun.sh 并行，按命令行开头锚定，防 pgrep 匹配到 ssh 命令本身）。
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
