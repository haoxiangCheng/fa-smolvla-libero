#!/usr/bin/env bash
# 2cpu 并行评测队列（v1 恢复版）。
# 来源：lab-wsl 仓库 logs/2cpu/scripts/prun.sh 与 prun.log / prun3.log 的日志格式（[wN] 时间 START/DONE/FAILED）。
# 任务 = $Q/pending/<名>.sh：每个文件一行 run_eval 命令，工作目录为项目根；完成后按 --out 写 host.txt。
# 用法：nohup bash scripts/prun.sh <并行数 4-8> > queue/logs/prun.log 2>&1 &
# 与 lab-wsl 的差异：多任务并行；失败只杀本任务进程组再重试（run_eval 按批续跑），不 pkill 全部 forkserver。
# 控制：$Q/STOP 存在则不再领取新任务；$Q/FINISH 存在且 pending 空则退出。
# E6 计时任务（任务名含 E6）不进并行池：置 $Q/EXCLUSIVE 后等其余任务排空再独占运行。
PROJ=${PROJ:-/root/projects/vla-hw3}
cd "$PROJ" || exit 1
source scripts/env_2cpu.sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
Q=${Q:-$PROJ/queue}
mkdir -p "$Q"/{pending,running,done,failed,logs}
N=${1:-6}
[ "$N" -lt 4 ] && N=4
[ "$N" -gt 8 ] && N=8
STAGGER=${STAGGER:-15}

order() {  # E6 任务排到最后（独占前先让普通任务被领走）
  ls "$Q"/pending/*.sh 2>/dev/null | awk -F/ '{k=$NF; if (k ~ /E6/) k="zz" k; print k "\t" $0}' | sort | cut -f2
}
is_excl() { case "$(basename "$1")" in *E6*) return 0;; esac; return 1; }
running_n() { ls "$Q"/running 2>/dev/null | wc -l; }

host_note() {  # 结果目录写机器说明，便于溯源与跨机配对时区分
  local out=$1; [ -d "$out" ] || return 0
  { echo "host=2cpu ($(hostname))"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    echo "render=NVIDIA native EGL (lab-wsl 为 mesa d3d12)"; echo "git=$(git rev-parse --short HEAD)"; date '+%F %T'; } > "$out/host.txt"
}

JOB=""; EXCL_OWNER=""
claim() {  # 在锁内领取一个任务；独占任务同时写 EXCLUSIVE 标记（内容=本 worker pid）
  JOB=""; EXCL_OWNER=""
  exec 9>"$Q/.lock"; flock 9
  if [ -f "$Q/EXCLUSIVE" ] && ! kill -0 "$(cat "$Q/EXCLUSIVE" 2>/dev/null)" 2>/dev/null; then
    rm -f "$Q/EXCLUSIVE"   # 持有者已死，清掉陈旧标记
  fi
  if [ ! -f "$Q/EXCLUSIVE" ] && [ ! -f "$Q/STOP" ]; then
    for f in $(order); do
      if mv "$f" "$Q/running/" 2>/dev/null; then JOB=$Q/running/$(basename "$f"); break; fi
    done
    if [ -n "$JOB" ] && is_excl "$JOB"; then echo "$BASHPID" > "$Q/EXCLUSIVE"; EXCL_OWNER=1; fi
  fi
  flock -u 9; exec 9>&-
}

worker() {
  local w=$1
  while true; do
    claim
    if [ -z "$JOB" ]; then
      if [ -f "$Q/FINISH" ] && [ -z "$(ls "$Q"/pending/*.sh 2>/dev/null)" ]; then return 0; fi
      sleep 30; continue
    fi
    local name=$(basename "$JOB" .sh) log=$Q/logs/$name.log rc=1
    if [ -n "$EXCL_OWNER" ]; then  # E6 计时：等其余在跑任务结束，期间其他 worker 因 EXCLUSIVE 不再领取
      echo "[w$w] $(date '+%F %T') WAIT_EXCLUSIVE $name running=$(running_n)"
      while [ "$(running_n)" -gt 1 ]; do sleep 5; done
    fi
    echo "[w$w] $(date '+%F %T') START $name (N=$N)"
    for i in 1 2 3; do
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid bash "$JOB" >> "$log" 2>&1 & local pid=$!
      wait $pid; rc=$?
      [ $rc -eq 0 ] && break
      echo "[w$w] $name 第 $i 次失败 rc=$rc" | tee -a "$log"
      pkill -KILL -g $pid 2>/dev/null; sleep 10
    done
    local out=$(grep -oP '(?<=--out )\S+' "$JOB" | head -1)
    if [ $rc -eq 0 ]; then host_note "$out"; mv "$JOB" $Q/done/; st=DONE; else mv "$JOB" $Q/failed/; st="FAILED rc=$rc"; fi
    [ -n "$EXCL_OWNER" ] && rm -f "$Q/EXCLUSIVE"
    echo "[w$w] $(date '+%F %T') $st $name"
  done
}

echo "[prun] $(date '+%F %T') START N=$N queue=$Q"
for w in $(seq 1 $N); do worker $w & sleep "$STAGGER"; done
wait
echo "[prun] $(date '+%F %T') ALL_IDLE"
