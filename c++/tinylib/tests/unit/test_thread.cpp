// tests/unit/test_thread.cpp  (TASK-C1)
// Unit tests for q_thread.h: Thread / Runnable / ThreadControl.
#include "doctest.h"
#include "tinylib_thread.h"

#include <atomic>
#include <chrono>
#include <unistd.h>  // usleep

using tinylib::Thread;
using tinylib::ThreadControl;
using tinylib::ThreadControlException;
using tinylib::Runnable;

// ---------------------------------------------------------------------------
// Simple counter thread
// ---------------------------------------------------------------------------

struct CountThread : public Thread {
  std::atomic<int> count{0};
  int target;
  explicit CountThread(int n) : target(n) {}
  void run() override {
    for (int i = 0; i < target; ++i) {
      ++count;
    }
  }
};

// ---------------------------------------------------------------------------
// Basic start / join
// ---------------------------------------------------------------------------

TEST_CASE("Thread: start and join executes run()") {
  CountThread t(100);
  ThreadControl tc = t.Start();
  tc.Join();
  CHECK(t.count.load() == 100);
}

TEST_CASE("Thread::IsAlive is false before start and after join") {
  CountThread t(10);
  CHECK(t.IsAlive() == false);
  ThreadControl tc = t.Start();
  tc.Join();
  CHECK(t.IsAlive() == false);
}

TEST_CASE("Thread::Id is non-zero after start") {
  CountThread t(1);
  CHECK(t.Id() == 0);
  ThreadControl tc = t.Start();
  CHECK(t.Id() != 0);
  tc.Join();
}

// ---------------------------------------------------------------------------
// Detach
// ---------------------------------------------------------------------------

TEST_CASE("Thread: detach does not block main thread") {
  struct SleepThread : public Thread {
    std::atomic<bool> done{false};
    void run() override {
      usleep(50000);  // 50 ms
      done.store(true);
    }
  };

  SleepThread t;
  ThreadControl tc = t.Start();
  tc.Detach();  // must not throw; must not block
  // We cannot join a detached thread; just verify detach didn't crash.
  usleep(100000);  // wait for the thread to finish naturally
  CHECK(t.done.load() == true);
}

// ---------------------------------------------------------------------------
// ThreadControl::Sleep
// ---------------------------------------------------------------------------

TEST_CASE("ThreadControl::Sleep sleeps for approximately the requested time") {
  auto before = std::chrono::steady_clock::now();
  ThreadControl::Sleep(50);  // 50 ms
  auto after = std::chrono::steady_clock::now();
  auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(after - before).count();
  CHECK(elapsed_ms >= 40);   // allow 10 ms slack
  CHECK(elapsed_ms <= 500);  // must not sleep forever
}

// ---------------------------------------------------------------------------
// ThreadControl::Yield smoke test
// ---------------------------------------------------------------------------

TEST_CASE("ThreadControl::Yield does not throw") {
  CHECK_NOTHROW(ThreadControl::Yield());
}

// ---------------------------------------------------------------------------
// ThreadControlException
// ---------------------------------------------------------------------------

TEST_CASE("ThreadControlException carries message") {
  ThreadControlException ex("test error");
  CHECK(std::string(ex.what()).find("test error") != std::string::npos);
}

// ---------------------------------------------------------------------------
// Compat aliases
// ---------------------------------------------------------------------------

TEST_CASE("Q_Thread alias compiles and works") {
  struct T : tinylib::Q_Thread {
    std::atomic<bool> ran{false};
    void run() override { ran.store(true); }
  };
  T t;
  tinylib::Q_ThreadControl tc = t.Start();
  tc.Join();
  CHECK(t.ran.load() == true);
}
