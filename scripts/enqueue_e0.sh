#!/usr/bin/env bash
# E0 复现入队：主底座 4 套 × 10 任务 × 10 局 × 3 种子；备选底座仅 Spatial。
cd "$(dirname "$0")/.."
# baseline.txt：arXiv:2611.38676 执行 10 步的数值（版本/样本量不同），仅供 sentinel 告警
add() {  # 序号 套件 底座 参考成功率
  run=results/E0/$3_$2; mkdir -p $run; [ -n "${4:-}" ] && echo "$4" > $run/baseline.txt
  cat > queue/pending/$1_E0_$3_$2.sh <<JOB
export HF_HUB_OFFLINE=1
python eval/run_eval.py --policy $3 --suite $2 --out $run
JOB
}
add 10 libero_spatial main 0.754
add 11 libero_10      main 0.706
add 12 libero_object  main 0.928
add 13 libero_goal    main 0.890
add 14 libero_spatial reference
ls queue/pending
