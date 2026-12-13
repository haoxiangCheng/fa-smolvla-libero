#!/usr/bin/env bash
# 启动队列与哨兵（脱离 ssh 会话）。EPISODE_REF_S=S1 实测最慢整批墙钟（备选底座 232s），超 3 倍停队列。
cd "$(dirname "$0")/.."; source scripts/env.sh
if ! pgrep -f "^bash scripts/queue_run.sh" >/dev/null; then setsid nohup bash scripts/queue_run.sh >> logs/queue.log 2>&1 < /dev/null & fi
if ! pgrep -f "^.env/bin/python scripts/sentinel.py" >/dev/null; then EPISODE_REF_S=${EPISODE_REF_S:-240} setsid nohup .env/bin/python scripts/sentinel.py >> logs/sentinel.log 2>&1 < /dev/null & fi
