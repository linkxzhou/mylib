// tests/unit/test_lock.cpp  (TASK-C5)
// Unit tests for q_lock.h: LockT / TryLockT / ReadLockT / WriteLockT / EmptyMutex.
#include "doctest.h"
#include "tinylib_lock.h"
#include "tinylib_thread_mutex.h"
#include "tinylib_thread_rwlock.h"

#include <atomic>
#include <thread>
#include <vector>

using tinylib::LockT;
using tinylib::TryLockT;
using tinylib::EmptyMutex;
using tinylib::ReadLockT;
using tinylib::WriteLockT;
using tinylib::ThreadMutex;
using tinylib::ThreadReadWrite;

// ---------------------------------------------------------------------------
// LockT<ThreadMutex>
// ---------------------------------------------------------------------------

TEST_CASE("LockT: RAII acquires and releases mutex") {
  ThreadMutex m;
  {
    LockT<ThreadMutex> lk(m);
    CHECK(lk.Acquired() == true);
  }
  // After scope, mutex must be unlocked — tryLock should succeed.
  CHECK(m.tryLock() == true);
  m.unlock();
}

TEST_CASE("LockT: manual Release and Acquire cycle") {
  ThreadMutex m;
  {
    TryLockT<ThreadMutex> tlk(m);
    CHECK(tlk.Acquired() == true);
    tlk.Release();
    CHECK(tlk.Acquired() == false);
    tlk.Acquire();
    CHECK(tlk.Acquired() == true);
  }
}

TEST_CASE("LockT: RAII unlocks even when exception is thrown") {
  ThreadMutex m;
  bool unlocked = false;
  try {
    LockT<ThreadMutex> lk(m);
    throw std::runtime_error("test");
  } catch (...) {}
  // mutex must be free now
  unlocked = m.tryLock();
  if (unlocked) m.unlock();
  CHECK(unlocked == true);
}

TEST_CASE("LockT: mutual exclusion across threads") {
  ThreadMutex m;
  int counter = 0;
  const int kIter = 1000;

  auto worker = [&]() {
    for (int i = 0; i < kIter; ++i) {
      LockT<ThreadMutex> lk(m);
      ++counter;
    }
  };

  std::thread t1(worker), t2(worker);
  t1.join();
  t2.join();
  CHECK(counter == 2 * kIter);
}

// ---------------------------------------------------------------------------
// TryLockT
// ---------------------------------------------------------------------------

TEST_CASE("TryLockT: succeeds when mutex is free") {
  ThreadMutex m;
  TryLockT<ThreadMutex> lk(m);
  CHECK(lk.Acquired() == true);
}

TEST_CASE("TryLockT: fails when mutex is already held by another thread") {
  ThreadMutex m;
  m.lock();  // hold from this thread

  bool acquired = false;
  std::thread t([&]() {
    TryLockT<ThreadMutex> lk(m);
    acquired = lk.Acquired();
  });
  t.join();

  m.unlock();
  CHECK(acquired == false);
}

// ---------------------------------------------------------------------------
// EmptyMutex
// ---------------------------------------------------------------------------

TEST_CASE("EmptyMutex: lock/unlock/trylock always succeed") {
  EmptyMutex em;
  CHECK(em.lock()    == 0);
  CHECK(em.unlock()  == 0);
  CHECK(em.trylock() == true);
}

TEST_CASE("LockT<EmptyMutex>: works with EmptyMutex (no-op)") {
  EmptyMutex em;
  {
    LockT<EmptyMutex> lk(em);
    CHECK(lk.Acquired() == true);
  }
}

// ---------------------------------------------------------------------------
// ReadLockT / WriteLockT
// ---------------------------------------------------------------------------

TEST_CASE("ReadLockT: multiple readers can hold simultaneously") {
  ThreadReadWrite rw;
  std::atomic<int> readers{0};
  const int kReaders = 4;
  std::vector<std::thread> threads;

  for (int i = 0; i < kReaders; ++i) {
    threads.emplace_back([&]() {
      ReadLockT<ThreadReadWrite> lk(rw);
      ++readers;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      --readers;
    });
  }
  for (auto& t : threads) t.join();
  CHECK(readers.load() == 0);
}

TEST_CASE("WriteLockT: exclusive write lock") {
  ThreadReadWrite rw;
  int shared = 0;
  const int kIter = 500;

  auto writer = [&]() {
    for (int i = 0; i < kIter; ++i) {
      WriteLockT<ThreadReadWrite> lk(rw);
      ++shared;
    }
  };

  std::thread t1(writer), t2(writer);
  t1.join();
  t2.join();
  CHECK(shared == 2 * kIter);
}

// ---------------------------------------------------------------------------
// Compat aliases
// ---------------------------------------------------------------------------

TEST_CASE("Q_LockT alias compiles") {
  ThreadMutex m;
  tinylib::Q_LockT<ThreadMutex> lk(m);
  CHECK(lk.Acquired() == true);
}

TEST_CASE("Q_EmptyMutex alias compiles") {
  tinylib::Q_EmptyMutex em;
  CHECK(em.lock() == 0);
}
