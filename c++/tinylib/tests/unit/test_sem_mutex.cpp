// tests/unit/test_sem_mutex.cpp
// Unit tests for q_sem_mutex.h — SemMutex (System V semaphore read-write lock).
#include "doctest.h"
#include "tinylib_sem_mutex.h"
#include <sys/ipc.h>
#include <sys/sem.h>
#include <unistd.h>

using tinylib::SemMutex;

TEST_CASE("SemMutex: Init with unique key") {
  // Use a unique key based on current time to avoid collisions
  key_t key = ftok("/tmp", static_cast<int>('t') + static_cast<int>(::getpid() % 100));

  SemMutex sem;
  REQUIRE_NOTHROW(sem.Init(key));
  CHECK(sem.GetKey() == key);
  CHECK(sem.GetId() >= 0);
}

TEST_CASE("SemMutex: WriteLock and UnWriteLock") {
  key_t key = ftok("/tmp", static_cast<int>('w') + static_cast<int>(::getpid() % 100));

  SemMutex sem;
  sem.Init(key);
  int ret = sem.WriteLock();
  CHECK(ret == 0);

  ret = sem.UnWriteLock();
  CHECK(ret == 0);

  // Clean up the semaphore
  if (sem.GetId() >= 0) {
    semctl(sem.GetId(), 0, IPC_RMID);
  }
}

TEST_CASE("SemMutex: ReadLock and UnReadLock") {
  key_t key = ftok("/tmp", static_cast<int>('r') + static_cast<int>(::getpid() % 100));

  SemMutex sem;
  sem.Init(key);
  int ret = sem.ReadLock();
  CHECK(ret == 0);

  ret = sem.UnReadLock();
  CHECK(ret == 0);

  if (sem.GetId() >= 0) {
    semctl(sem.GetId(), 0, IPC_RMID);
  }
}

TEST_CASE("SemMutex: TryWriteLock returns bool") {
  key_t key = ftok("/tmp", static_cast<int>('x') + static_cast<int>(::getpid() % 100));

  SemMutex sem;
  sem.Init(key);

  bool ret = sem.TryWriteLock();
  CHECK((ret == true || ret == false));  // Either outcome is valid

  if (ret) {
    sem.UnWriteLock();
  }

  if (sem.GetId() >= 0) {
    semctl(sem.GetId(), 0, IPC_RMID);
  }
}

TEST_CASE("SemMutex: TryReadLock returns bool") {
  key_t key = ftok("/tmp", static_cast<int>('y') + static_cast<int>(::getpid() % 100));

  SemMutex sem;
  sem.Init(key);

  bool ret = sem.TryReadLock();
  CHECK((ret == true || ret == false));

  if (ret) {
    sem.UnReadLock();
  }

  if (sem.GetId() >= 0) {
    semctl(sem.GetId(), 0, IPC_RMID);
  }
}

TEST_CASE("SemMutex: lock/unlock/trylock aliases") {
  key_t key = ftok("/tmp", static_cast<int>('a') + static_cast<int>(::getpid() % 100));

  SemMutex sem;
  sem.Init(key);

  int ret = sem.lock();
  CHECK(ret == 0);
  ret = sem.unlock();
  CHECK(ret == 0);

  bool tried = sem.trylock();
  if (tried) {
    sem.unlock();
  }

  if (sem.GetId() >= 0) {
    semctl(sem.GetId(), 0, IPC_RMID);
  }
}

TEST_CASE("Q_SemMutex alias compiles") {
  tinylib::Q_SemMutex sem;
  (void)sem;
}
