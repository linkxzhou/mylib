#!/bin/bash
# 验证所有29个入口脚本的 smoke test
# 使用方式：bash verify_all.sh
set -e

PASS=0
FAIL=0
SKIP=0

for i in $(seq 1 29); do
    # 查找编号为 i 的脚本（如 1-config.py, 10-pretrain.py）
    f=$(ls ${i}-*.py 2>/dev/null | head -1)
    if [ -z "$f" ]; then
        echo "=== [SKIP] 脚本 ${i}-*.py 不存在 ==="
        SKIP=$((SKIP + 1))
        continue
    fi
    echo "=== [$i/29] $f ==="
    if python "$f" --smoke 2>&1; then
        PASS=$((PASS + 1))
    else
        echo "FAIL: $f"
        FAIL=$((FAIL + 1))
        # 不立即 exit，继续测试其他脚本
    fi
    echo ""
done

echo "============================================"
echo "  通过: $PASS / $((PASS + FAIL + SKIP))"
echo "  失败: $FAIL"
echo "  跳过: $SKIP"
echo "============================================"

if [ $FAIL -gt 0 ]; then
    exit 1
fi
echo "所有脚本 smoke test 通过 ✓"
