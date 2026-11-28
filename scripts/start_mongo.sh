#!/bin/bash
# Start local mongod for the drone-monitoring-ai project (no auth, local dev only).
# dbpath: /home/hatch/workspace/drone-monitoring-ai/data/mongodb
# bind: 127.0.0.1, port: 27017, log: runs/mongod.log
set -e
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DBPATH="$PROJECT_DIR/data/mongodb"
LOGPATH="$PROJECT_DIR/runs/mongod.log"
mkdir -p "$DBPATH" "$(dirname "$LOGPATH")"
if pgrep -x mongod >/dev/null 2>&1; then
  echo "mongod already running (pid $(pgrep -x mongod | head -1))"
  exit 0
fi
nohup mongod --dbpath "$DBPATH" --bind_ip 127.0.0.1 --port 27017 --logpath "$LOGPATH" --fork
echo "mongod started: dbpath=$DBPATH port=27017 log=$LOGPATH"
