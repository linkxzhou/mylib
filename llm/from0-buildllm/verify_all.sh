#!/bin/bash
# 验证所有29个入口脚本在Apple MPS上的smoke test
set -e

for i in $(seq 1 29); do
    f="${i}-$(ls ${i}*.py 2>/dev/null | head -1)"
    if [ -z "$f" ]; then
        continue
    fi
    echo "=== $f ==="
    python "$f" --smoke || { echo "FAIL: $f"; exit 1; }
    echo ""
done

echo "所有29个脚本smoke test通过"
