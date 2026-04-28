// tests/unit/test_thread_mutex.cpp  (TASK-C2)
// Tests for q_thread_mutex.h: ThreadMutex / ThreadRecMutex.
#include "doctest.h"
#include "tinylib_thread_mutex.h"

#include <thread>
#include <vector>

using tinylib::ThreadMutex;
using tinylib::ThreadRecMutex;

TEST_CASE("ThreadMutex: lock/unlock does not deadlock") {
  ThreadMutex m;
  m.lock();
  m.unlock();
}

TEST_CASE("ThreadMutex: tryLock returns true when unlocked") {
  ThreadMutex m;
  CHECK(m.tryLock() == true);
  m.unlock();
}

TEST_CASE("ThreadMutex: tryLock returns false when already held") {
  ThreadMutex m;
  m.lock();
  // A second tryLock on the same mutex from same thread (non-recursive):
  // On some platforms tryLock may deadlock or return EDEADLK; use EDEADLK guard.
  // More portable: use a second thread.
  bool locked = false;
  bool done   = false;
  std::thread t([&]() {
    locked = m.tryLock();
    done   = true;
  });
  t.join();
  CHECK(done);
  CHECK(locked == false);
  m.unlock();
}

TEST_CASE("ThreadRecMutex: same thread can re-lock (recursive)") {
  ThreadRecMutex m;
  m.lock();
  m.lock();   // recursive — must not deadlock
  m.unlock();
  m.unlock();
}

TEST_CASE("ThreadMutex: mutual exclusion across threads") {
  ThreadMutex m;
  int counter = 0;
  const int kIter = 1000;

  auto worker = [&]() {
    for (int i = 0; i < kIter; ++i) {
      m.lock();
      ++counter;
      m.unlock();
    }
  };

  std::thread t1(worker), t2(worker);
  t1.join();
  t2.join();

  CHECK(counter == 2 * kIter);
}

TEST_CASE("Q_ThreadMutex alias smoke test") {
  tinylib::Q_ThreadMutex m;
  m.lock();
  m.unlock();
}
