#!/usr/bin/env bash
# GPU 串行任务队列（lab-wsl）。
# 任务 = queue/pending/<序号>_<实验编号>_<名称>.sh，可执行的 bash 片段，工作目录为项目根。
# 运行：nohup bash scripts/queue_run.sh > logs/queue.log 2>&1 &
# 控制文件：
#   queue/HOLD  存在则不启动新任务（用户声明 lab-wsl 空闲前必须保留）
#   queue/STOP  存在则停止当前任务并退出（sentinel 触发红线时写入，内容为原因）
set -uo pipefail
PROJ=${PROJ:-$HOME/projects/vla-hw3}
cd "$PROJ"
Q=queue; mkdir -p $Q/pending $Q/running $Q/done $Q/failed logs/jobs
source $PROJ/scripts/env.sh
GPU_FREE_MAX_MIB=${GPU_FREE_MAX_MIB:-2000}   # 启动前显存占用上限（防 Qwen4 未卸载）

while true; do
  if [ -f $Q/STOP ]; then echo "[queue] STOP: $(cat $Q/STOP)"; exit 1; fi
  if [ -f $Q/HOLD ]; then sleep 60; continue; fi
  job=$(ls $Q/pending/*.sh 2>/dev/null | sort | head -1)
  if [ -z "$job" ]; then sleep 60; continue; fi
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  if [ "${used:-0}" -gt "$GPU_FREE_MAX_MIB" ]; then
    echo "[queue] $(date '+%F %T') GPU 已占用 ${used}MiB（Qwen4 未卸载？），等待"; sleep 120; continue
  fi
  name=$(basename "$job" .sh)
  mv "$job" $Q/running/
  log=logs/jobs/$name.log
  echo "[queue] $(date '+%F %T') START $name" | tee -a logs/queue_history.log
  JOB_NAME=$name setsid bash $Q/running/$name.sh > "$log" 2>&1 &   # 独立进程组，STOP 时连 python 一起杀
  pid=$!; echo $pid > $Q/running/$name.pid
  while kill -0 $pid 2>/dev/null; do
    if [ -f $Q/STOP ]; then kill -TERM -- -$pid; sleep 10; kill -KILL -- -$pid 2>/dev/null; fi
    sleep 30
  done
  wait $pid; rc=$?
  rm -f $Q/running/$name.pid
  if [ $rc -eq 0 ]; then mv $Q/running/$name.sh $Q/done/; st=DONE; else mv $Q/running/$name.sh $Q/failed/; st="FAILED rc=$rc"; fi
  echo "[queue] $(date '+%F %T') $st $name" | tee -a logs/queue_history.log
done
