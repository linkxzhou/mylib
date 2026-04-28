// tests/unit/test_monitor.cpp  (TASK-C6)
// Unit tests for q_monitor.h: Monitor / ThreadLock / ThreadRecLock.
#include "doctest.h"
#include "tinylib_monitor.h"

#include <atomic>
#include <chrono>
#include <thread>

using tinylib::ThreadLock;
using tinylib::ThreadRecLock;

// ---------------------------------------------------------------------------
// Basic lock / unlock via RAII Lock
// ---------------------------------------------------------------------------

TEST_CASE("ThreadLock: RAII Lock acquires and releases") {
  ThreadLock m;
  {
    ThreadLock::Lock lk(m);
    CHECK(lk.Acquired() == true);
  }
  // After scope, lock must be free — TryLock should succeed.
  ThreadLock::TryLock tlk(m);
  CHECK(tlk.Acquired() == true);
}

// ---------------------------------------------------------------------------
// wait / notify (producer-consumer)
// ---------------------------------------------------------------------------

TEST_CASE("ThreadLock: wait/notify producer-consumer") {
  ThreadLock m;
  int value = 0;
  bool ready = false;

  std::thread producer([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    ThreadLock::Lock lk(m);
    value = 42;
    ready = true;
    m.notify();
  });

  {
    ThreadLock::Lock lk(m);
    while (!ready) {
      m.wait();
    }
    CHECK(value == 42);
  }
  producer.join();
}

// ---------------------------------------------------------------------------
// timedWait — timeout path
// ---------------------------------------------------------------------------

TEST_CASE("ThreadLock: timedWait returns false on timeout") {
  ThreadLock m;
  bool signaled = false;

  // No producer; timedWait should time out.
  ThreadLock::Lock lk(m);
  bool result = m.timedWait(50);  // 50 ms timeout
  CHECK(result == false);
  CHECK(signaled == false);
}

// ---------------------------------------------------------------------------
// timedWait — signal path
// ---------------------------------------------------------------------------

TEST_CASE("ThreadLock: timedWait returns true when signaled before timeout") {
  ThreadLock m;
  bool got_signal = false;

  std::thread t([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    ThreadLock::Lock lk(m);
    m.notify();
  });

  {
    ThreadLock::Lock lk(m);
    bool result = m.timedWait(500);  // 500 ms — producer fires at 20 ms
    got_signal = result;
  }
  t.join();
  CHECK(got_signal == true);
}

// ---------------------------------------------------------------------------
// notifyAll wakes all waiters
// ---------------------------------------------------------------------------

TEST_CASE("ThreadLock: notifyAll wakes all waiting threads") {
  ThreadLock m;
  std::atomic<int> woken{0};
  const int kWaiters = 4;
  std::atomic<bool> start{false};

  auto waiter = [&]() {
    ThreadLock::Lock lk(m);
    while (!start.load()) {
      m.wait();
    }
    ++woken;
  };

  std::vector<std::thread> threads;
  threads.reserve(kWaiters);
  for (int i = 0; i < kWaiters; ++i) threads.emplace_back(waiter);

  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  {
    ThreadLock::Lock lk(m);
    start.store(true);
    m.notifyAll();
  }
  for (auto& t : threads) t.join();
  CHECK(woken.load() == kWaiters);
}

// ---------------------------------------------------------------------------
// ThreadRecLock: recursive locking from same thread
// ---------------------------------------------------------------------------

TEST_CASE("ThreadRecLock: same thread can lock recursively") {
  ThreadRecLock m;
  ThreadRecLock::Lock lk1(m);
  // Recursive — must not deadlock.
  ThreadRecLock::Lock lk2(m);
  CHECK(lk1.Acquired() == true);
  CHECK(lk2.Acquired() == true);
}

// ---------------------------------------------------------------------------
// Compat aliases
// ---------------------------------------------------------------------------

TEST_CASE("Q_ThreadLock alias compiles") {
  tinylib::Q_ThreadLock m;
  tinylib::Q_ThreadLock::Lock lk(m);
  CHECK(lk.Acquired() == true);
}

TEST_CASE("Q_ThreadRecLock alias compiles") {
  tinylib::Q_ThreadRecLock m;
  tinylib::Q_ThreadRecLock::Lock lk1(m);
  tinylib::Q_ThreadRecLock::Lock lk2(m);  // recursive
  CHECK(lk1.Acquired() == true);
}
