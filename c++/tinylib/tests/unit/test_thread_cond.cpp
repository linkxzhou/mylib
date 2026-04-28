// tests/unit/test_thread_cond.cpp
// Unit tests for q_thread_cond.h — ThreadCond.
#include "doctest.h"
#include "tinylib_thread_cond.h"
#include "tinylib_lock.h"
#include "tinylib_thread_mutex.h"
#include <thread>

using tinylib::ThreadCond;
using tinylib::ThreadMutex;
using tinylib::LockT;

TEST_CASE("ThreadCond: signal wakes one waiting thread") {
  ThreadMutex mutex;
  ThreadCond cond;
  bool ready = false;

  std::thread waiter([&]() {
    LockT<ThreadMutex> lk(mutex);
    while (!ready) {
      cond.wait(mutex);
    }
  });

  // Give the waiter time to start waiting
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  {
    LockT<ThreadMutex> lk(mutex);
    ready = true;
  }
  cond.signal();
  waiter.join();
  CHECK(ready == true);
}

TEST_CASE("ThreadCond: broadcast wakes all waiting threads") {
  ThreadMutex mutex;
  ThreadCond cond;
  int count = 0;
  const int num_threads = 3;

  std::vector<std::thread> threads;
  for (int i = 0; i < num_threads; i++) {
    threads.emplace_back([&]() {
      LockT<ThreadMutex> lk(mutex);
      while (count < num_threads) {
        cond.wait(mutex);
      }
    });
  }

  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  {
    LockT<ThreadMutex> lk(mutex);
    count = num_threads;
  }
  cond.broadcast();

  for (auto& t : threads) {
    t.join();
  }
  CHECK(count == num_threads);
}

TEST_CASE("ThreadCond: timedWait returns false on timeout") {
  ThreadMutex mutex;
  ThreadCond cond;

  LockT<ThreadMutex> lk(mutex);
  bool result = cond.timedWait(mutex, 50);  // 50ms timeout
  CHECK(result == false);
}

TEST_CASE("ThreadCond: AbsTime returns future timespec") {
  ThreadCond cond;
  timespec ts = cond.AbsTime(1000);  // 1 second from now
  // Should be in the future
  CHECK(ts.tv_sec > 0);
}

TEST_CASE("Q_ThreadCond alias compiles") {
  tinylib::Q_ThreadCond cond;
  (void)cond;
}
