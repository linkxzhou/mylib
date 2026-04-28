#!/usr/bin/env bash
# =============================================================================
# smoke_test.sh — 逐一启动每个并发模型并验证 HTTP 200 响应
# 用法: bash tests/smoke_test.sh [port]
# =============================================================================

set -euo pipefail

PORT=${1:-18080}
SERVER=./server
PASS=0
FAIL=0
FAILED_MODELS=""

MODELS=(
    single_process multi_process multi_thread
    process_pool1 process_pool2 thread_pool
    leader_follower select poll epoll kqueue
    reactor coroutine event_loop work_stealing
    actor fiber producer_consumer half_sync_async
    proactor pipeline hybrid
)

if [ ! -x "$SERVER" ]; then
    echo "[ERROR] $SERVER not found. Run 'make' first."
    exit 1
fi

cleanup() {
    [ -n "${SRV_PID:-}" ] && kill "$SRV_PID" 2>/dev/null || true
}
trap cleanup EXIT

for model in "${MODELS[@]}"; do
    # 启动服务器到后台
    "$SERVER" "$model" "$PORT" &>/dev/null &
    SRV_PID=$!
    sleep 1

    # 发送请求并获取状态码
    HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" --connect-timeout 2 "http://localhost:$PORT/" 2>/dev/null || echo "000")

    kill "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
    sleep 0.3  # 等待端口释放

    if [ "$HTTP_CODE" = "200" ]; then
        echo "  [PASS] $model → HTTP $HTTP_CODE"
        PASS=$((PASS + 1))
    else
        echo "  [FAIL] $model → HTTP $HTTP_CODE"
        FAIL=$((FAIL + 1))
        FAILED_MODELS="$FAILED_MODELS $model"
    fi
done

echo ""
echo "========================================"
echo "Results: $PASS passed, $FAIL failed"
if [ $FAIL -gt 0 ]; then
    echo "Failed models:$FAILED_MODELS"
    exit 1
fi
echo "All models passed!"
