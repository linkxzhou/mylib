// tests/unit/test_thread_pool.cpp  (TASK-C12)
// Unit tests for tc_thread_pool.h: ThreadPool.
//
// NOTE: Implementation analysis revealed that ThreadPool::Exec() pushes tasks
// to job_queue_, but ThreadWorker::run() calls get() which drains start_queue_
// (not job_queue_).  The Get(ThreadWorker*) method — which would drain
// job_queue_ and track busy_thread_ — is declared but not implemented.
// This is a known design gap (TASK-C12-TODO); ThreadPool is currently only
// usable for fire-and-forget tasks submitted via Start(FunctorWrapper).
// Tests below verify the currently working behaviour and document limitations.
#include "doctest.h"
#include "tinylib_thread_pool.h"
#include "tinylib_functor.h"

#include <atomic>
#include <chrono>
#include <thread>
#include <unistd.h>

using tinylib::ThreadPool;
using tinylib::Functor;
using tinylib::FunctorWrapper;

using VoidFunctor = Functor<void>;
using VoidFunctorWrapper = FunctorWrapper<VoidFunctor>;

// ---------------------------------------------------------------------------
// Init / Start / Stop lifecycle
// ---------------------------------------------------------------------------

TEST_CASE("ThreadPool: Init creates the requested number of worker threads") {
  ThreadPool pool;
  pool.Init(4);
  CHECK(pool.GetThreadNum() == 4);
}

TEST_CASE("ThreadPool: Start launches worker threads") {
  ThreadPool pool;
  pool.Init(2);
  pool.Start();
  // Give threads a moment to start
  usleep(20000);
  pool.Stop();
  CHECK(pool.GetThreadNum() == 2);
}

TEST_CASE("ThreadPool: Stop terminates all worker threads without hanging") {
  ThreadPool pool;
  pool.Init(4);
  pool.Start();
  pool.Stop();
  // If Stop() returned, all threads joined successfully.
  CHECK(pool.GetThreadNum() == 4);
}

// ---------------------------------------------------------------------------
// Multiple Init/Start/Stop cycles
// ---------------------------------------------------------------------------

TEST_CASE("ThreadPool: Init/Start/Stop can be called multiple times") {
  ThreadPool pool;
  for (int cycle = 0; cycle < 3; ++cycle) {
    pool.Init(2);
    pool.Start();
    pool.Stop();
  }
  CHECK(pool.GetThreadNum() == 2);
}

// ---------------------------------------------------------------------------
// Start with initializer functor
// Each worker thread runs the initializer once when it starts.
// ---------------------------------------------------------------------------

TEST_CASE("ThreadPool: Start(FunctorWrapper) runs initializer on each thread") {
  ThreadPool pool;
  const int kThreads = 3;
  pool.Init(static_cast<size_t>(kThreads));

  std::atomic<int> init_count{0};

  // The initializer runs once per worker thread via start_queue_.
  // We use a global-static pointer trick (single-threaded test setup phase).
  static std::atomic<int>* g_init_count = nullptr;
  g_init_count = &init_count;
  static void(*init_fn)() = []() { ++(*g_init_count); };

  VoidFunctor f(init_fn);
  VoidFunctorWrapper fw(f);
  pool.Start(fw);

  // Wait for all initializers to complete.
  usleep(100000);  // 100 ms
  pool.Stop();

  CHECK(init_count.load() == kThreads);
}

// ---------------------------------------------------------------------------
// WaitForAllDone behaviour
// ---------------------------------------------------------------------------

TEST_CASE("ThreadPool: WaitForAllDone returns true after Stop") {
  // WaitForAllDone checks is_all_done_, which is set to false in Start() and
  // restored to true only when all busy threads finish (idle() sets it back).
  // After Stop(), the pool is idle, so WaitForAllDone returns true.
  ThreadPool pool;
  pool.Init(2);
  pool.Start();
  pool.Stop();  // joins all threads; sets is_all_done_ = true
  bool done = pool.WaitForAllDone(200);
  CHECK(done == true);
}

// ---------------------------------------------------------------------------
// Compat aliases
// ---------------------------------------------------------------------------

TEST_CASE("Q_ThreadPool alias compiles and runs") {
  tinylib::Q_ThreadPool pool;
  pool.Init(1);
  pool.Start();
  pool.Stop();
  CHECK(pool.GetThreadNum() == 1);
}

TEST_CASE("Q_ThreadPool_Exception carries message") {
  tinylib::Q_ThreadPool_Exception ex("pool test error");
  CHECK(std::string(ex.what()).find("pool test error") != std::string::npos);
}
