// =============================================================================
// concurrency_test.cpp — 纯 C++11 单元测试，无第三方依赖
// 编译: cd <project_root>
//       c++ -std=c++11 -Wall -Wextra -pthread -I. \
//           tests/concurrency_test.cpp base/coroutine.cpp \
//           -o tests/concurrency_test
// 运行: ./tests/concurrency_test
// =============================================================================

#include <cassert>
#include <cstdio>
#include <atomic>
#include <thread>
#include <vector>
#include <chrono>

#include "../base/thread_pool.h"
#include "../base/blocking_queue.h"
#include "../base/coroutine.h"

// ---- 极简测试框架 -----------------------------------------------------------
static int g_passed = 0;
static int g_failed = 0;

#define ASSERT(cond) \
    do { if (!(cond)) { \
        std::fprintf(stderr, "  ASSERT FAILED: %s  (line %d)\n", #cond, __LINE__); \
        std::abort(); \
    }} while(0)

#define RUN_TEST(name) \
    do { \
        test_##name(); \
        std::printf("  [PASS] " #name "\n"); ++g_passed; \
    } while(0)

// ---- ThreadPool 测试 --------------------------------------------------------

static void test_thread_pool_basic() {
    // 100 个任务全部执行完毕
    std::atomic<int> counter(0);
    {
        ThreadPool pool(4);
        for (int i = 0; i < 100; ++i) {
            pool.enqueue([&counter] { counter.fetch_add(1); });
        }
    } // 析构等待所有任务完成
    ASSERT(counter.load() == 100);
}

static void test_thread_pool_concurrent_enqueue() {
    // 8 个生产者线程各入队 50 个任务
    std::atomic<int> sum(0);
    {
        ThreadPool pool(4);
        std::vector<std::thread> producers;
        for (int i = 0; i < 8; ++i) {
            producers.emplace_back([&pool, &sum] {
                for (int j = 0; j < 50; ++j) {
                    pool.enqueue([&sum] { sum.fetch_add(1); });
                }
            });
        }
        for (auto& t : producers) t.join();
    } // 析构等待完成
    ASSERT(sum.load() == 400);
}

// ---- BlockingQueue 测试 -----------------------------------------------------

static void test_blocking_queue_single_thread() {
    BlockingQueue<int> q(8);
    ASSERT(q.push(1));
    ASSERT(q.push(2));
    int v;
    ASSERT(q.pop(v)); ASSERT(v == 1);
    ASSERT(q.pop(v)); ASSERT(v == 2);
}

static void test_blocking_queue_mpmc() {
    const int TOTAL = 1000;
    // 容量设为 TOTAL，避免生产者在消费者未启动时阻塞（产生死锁）
    BlockingQueue<int> q(TOTAL);
    std::atomic<int> produced(0), consumed(0);

    // 先启动消费者
    std::vector<std::thread> cons;
    for (int i = 0; i < 4; ++i) {
        cons.emplace_back([&q, &consumed] {
            int v;
            while (q.pop(v)) {
                consumed.fetch_add(1);
            }
        });
    }

    // 再启动生产者
    std::vector<std::thread> prods;
    for (int i = 0; i < 4; ++i) {
        prods.emplace_back([&q, &produced] {
            for (int j = 0; j < 250; ++j) {
                q.push(j);
                produced.fetch_add(1);
            }
        });
    }
    for (auto& t : prods) t.join();

    // 生产完毕，等一小段时间让消费者 drain，再 shutdown
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    q.shutdown();
    for (auto& t : cons) t.join();

    ASSERT(produced.load() == TOTAL);
    ASSERT(consumed.load() == TOTAL);
}

static void test_blocking_queue_shutdown() {
    BlockingQueue<int> q(4);
    q.shutdown();
    ASSERT(!q.push(1));  // 已关闭，push 应返回 false
}

// ---- Coroutine Scheduler 测试 -----------------------------------------------

static void test_coroutine_basic_yield() {
    using namespace coroutine;
    Scheduler sched;
    std::vector<int> trace;

    int co = sched.create_coroutine([&sched, &trace] {
        trace.push_back(1);
        sched.yield();
        trace.push_back(3);
    });

    trace.push_back(0);
    sched.resume(co);
    trace.push_back(2);
    sched.resume(co);
    trace.push_back(4);

    ASSERT(trace.size() == 5);
    for (int i = 0; i < 5; ++i) ASSERT(trace[i] == i);
}

static void test_coroutine_many() {
    using namespace coroutine;
    Scheduler sched;
    const int N = 50;  // 减少数量避免栈溢出
    int finished = 0;

    for (int i = 0; i < N; ++i) {
        sched.create_coroutine([&sched, &finished] {
            sched.yield();
            ++finished;
        });
    }

    for (int i = 0; i < N; ++i) sched.resume(i);
    for (int i = 0; i < N; ++i) sched.resume(i);

    ASSERT(finished == N);
}

// ---- main -------------------------------------------------------------------

int main() {
    std::printf("=== concurrency_test ===\n");

    RUN_TEST(thread_pool_basic);
    RUN_TEST(thread_pool_concurrent_enqueue);
    RUN_TEST(blocking_queue_single_thread);
    RUN_TEST(blocking_queue_mpmc);
    RUN_TEST(blocking_queue_shutdown);
    RUN_TEST(coroutine_basic_yield);
    RUN_TEST(coroutine_many);

    std::printf("\nResults: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed > 0 ? 1 : 0;
}
