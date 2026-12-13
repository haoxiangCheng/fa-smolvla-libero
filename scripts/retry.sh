#!/usr/bin/env bash
# 用法：bash scripts/retry.sh <命令...>   最多跑 3 次；重试前清掉遗留的 env worker。
# 仅用于可按批续跑的评测（run_eval.py）。
for i in 1 2 3; do
  "$@" && exit 0
  rc=$?
  echo "[retry] 第 $i 次失败 rc=$rc $(date "+%F %T")"
  pkill -KILL -f "multiprocessing.forkserver"; sleep 10
done
exit $rc
