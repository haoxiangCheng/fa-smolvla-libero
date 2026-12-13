#!/usr/bin/env bash
# 启动队列与哨兵（脱离 ssh 会话）。EPISODE_REF_S=S1 实测最慢整批墙钟（备选底座 232s），超 3 倍停队列。
cd "$(dirname "$0")/.."; source scripts/env.sh
pgrep -f "bash scripts/queue_run.sh" >/dev/null || setsid nohup bash scripts/queue_run.sh >> logs/queue.log 2>&1 < /dev/null &
pgrep -f "scripts/sentinel.py" >/dev/null || EPISODE_REF_S=${EPISODE_REF_S:-240} setsid nohup .env/bin/python scripts/sentinel.py >> logs/sentinel.log 2>&1 < /dev/null &
