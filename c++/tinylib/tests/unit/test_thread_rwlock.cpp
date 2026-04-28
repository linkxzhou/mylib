// tests/unit/test_thread_rwlock.cpp
// Unit tests for q_thread_rwlock.h — ThreadRWLocker.
#include "doctest.h"
#include "tinylib_thread_rwlock.h"
#include <thread>
#include <vector>

using tinylib::ThreadRWLocker;
using tinylib::ThreadRLock;
using tinylib::ThreadWLock;

TEST_CASE("ThreadRWLocker: basic read lock / unlock") {
  ThreadRWLocker rw;
  rw.ReadLock();
  rw.Unlock();
  // If we get here without exception, it works
  CHECK(true);
}

TEST_CASE("ThreadRWLocker: basic write lock / unlock") {
  ThreadRWLocker rw;
  rw.WriteLock();
  rw.Unlock();
  CHECK(true);
}

TEST_CASE("ThreadRWLocker: multiple concurrent readers") {
  ThreadRWLocker rw;
  int shared_value = 0;
  const int num_readers = 4;
  std::vector<int> results(num_readers, 0);

  // Set value under write lock
  {
    rw.WriteLock();
    shared_value = 42;
    rw.Unlock();
  }

  std::vector<std::thread> threads;
  for (int i = 0; i < num_readers; i++) {
    threads.emplace_back([&, i]() {
      rw.ReadLock();
      results[i] = shared_value;
      rw.Unlock();
    });
  }

  for (auto& t : threads) {
    t.join();
  }

  for (int i = 0; i < num_readers; i++) {
    CHECK(results[i] == 42);
  }
}

TEST_CASE("ThreadRWLocker: RAII guards — ThreadRLock and ThreadWLock") {
  ThreadRWLocker rw;
  int value = 0;

  // Write guard
  {
    ThreadWLock wl(rw);
    value = 99;
  }

  // Read guard
  {
    ThreadRLock rl(rw);
    CHECK(value == 99);
  }
}

TEST_CASE("ThreadRWLocker: write lock protects data") {
  ThreadRWLocker rw;
  int counter = 0;
  const int iterations = 100;

  std::vector<std::thread> threads;
  for (int i = 0; i < 4; i++) {
    threads.emplace_back([&]() {
      for (int j = 0; j < iterations; j++) {
        rw.WriteLock();
        counter++;
        rw.Unlock();
      }
    });
  }

  for (auto& t : threads) {
    t.join();
  }

  CHECK(counter == 4 * iterations);
}

TEST_CASE("Q_ThreadRWLocker alias compiles") {
  tinylib::Q_ThreadRWLocker rw;
  rw.ReadLock();
  rw.Unlock();
}
