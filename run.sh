#!/usr/bin/env bash
# 启动知识库 Web 界面：./run.sh [端口]
set -e
cd "$(dirname "$0")"

VENV="${KB_VENV:-$HOME/venvs/kb-lab}"
if [ ! -x "$VENV/bin/kb" ]; then
  echo "没找到虚拟环境 $VENV，先建一个："
  echo "  uv venv $VENV --python 3.12"
  echo "  VIRTUAL_ENV=$VENV uv pip install torch --index-url https://download.pytorch.org/whl/cpu"
  echo "  VIRTUAL_ENV=$VENV uv pip install -e ."
  exit 1
fi

if [ ! -d data/chroma ]; then
  echo "索引还不存在，先建：$VENV/bin/kb build data/docs"
  exit 1
fi

echo "知识库：$(pwd)/data/chroma"
echo "打开 http://localhost:${1:-5000}"
exec "$VENV/bin/kb" serve --port "${1:-5000}"