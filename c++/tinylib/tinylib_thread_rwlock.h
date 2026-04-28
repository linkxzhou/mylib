#ifndef TINYLIB_THREAD_RWLOCK_H
#define TINYLIB_THREAD_RWLOCK_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件实现了基于POSIX的线程读写锁，用于线程间的读写同步。
// 支持多个读者同时访问，但写者独占访问。
//
// 主要功能：
// 1. 线程读写锁的创建和销毁
// 2. 读锁（共享锁）操作
// 3. 写锁（独占锁）操作
// 4. 尝试加锁（非阻塞）
// 5. 解锁操作
// 6. 自动资源管理（RAII）
//
// 使用注意事项：
// 1. 读锁允许多个线程同时持有
// 2. 写锁是独占的，持有写锁时其他线程无法获取读锁或写锁
// 3. 避免死锁，不要在持有锁时再次加锁
// 4. 使用RAII风格的锁保护类（ThreadRLock、ThreadWLock）
// 5. 仅在支持POSIX读写锁的系统上可用
// 6. 构造和析构可能抛出异常
// 7. 线程安全，但需要正确使用

#include "tinylib_lock.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <pthread.h>

#if !defined(linux) && (defined(__linux) || defined(__linux__))
#define linux
#endif

namespace tinylib {

/**
 * @brief 线程读写锁异常类
 */
struct ThreadRWException : public Exception {
  explicit ThreadRWException(const std::string& message) 
      : Exception(message) {}
  ThreadRWException(const std::string& message, int err)
      : Exception(message, err) {}
  ~ThreadRWException() noexcept {}
};

#if !defined(linux) || (defined __USE_UNIX98 || defined __USE_XOPEN2K)
/**
 * @brief 线程读写锁类
 * 
 * 封装POSIX读写锁，提供线程间的读写同步功能。
 * 支持多个读者同时访问，但写者独占访问。
 */
class ThreadRWLocker {
public:
  /**
   * @brief 构造函数，初始化读写锁
   * @throw ThreadRWException 如果初始化失败
   */
  ThreadRWLocker() {
    int ret = ::pthread_rwlock_init(&rwlock_, nullptr);
    assert(ret == 0);

    if (ret != 0) {
      throw ThreadRWException(
          "[ThreadRWLocker::ThreadRWLocker] pthread_rwlock_init error",
          ret);
    }
  }

  /**
   * @brief 析构函数，销毁读写锁
   */
  ~ThreadRWLocker() {
    int ret = ::pthread_rwlock_destroy(&rwlock_);
    if (ret != 0) {
      std::cerr << "[ThreadRWLocker::~ThreadRWLocker] pthread_rwlock_destroy "
                   "error: "
                << std::string(strerror(ret)) << std::endl;
    }
  }

  /**
   * @brief 获取读锁（共享锁）
   * @throw ThreadRWException 如果加锁失败
   * @note 多个线程可以同时持有读锁
   */
  void ReadLock() const {
    int ret = ::pthread_rwlock_rdlock(&rwlock_);
    if (ret != 0) {
      if (ret == EDEADLK) {
        throw ThreadRWException(
            "[ThreadRWLocker::ReadLock] pthread_rwlock_rdlock dead lock error",
            ret);
      } else {
        throw ThreadRWException(
            "[ThreadRWLocker::ReadLock] pthread_rwlock_rdlock error", ret);
      }
    }
  }

  /**
   * @brief 获取写锁（独占锁）
   * @throw ThreadRWException 如果加锁失败
   * @note 写锁是独占的，持有写锁时其他线程无法获取读锁或写锁
   */
  void WriteLock() const {
    int ret = ::pthread_rwlock_wrlock(&rwlock_);
    if (ret != 0) {
      if (ret == EDEADLK) {
        throw ThreadRWException(
            "[ThreadRWLocker::WriteLock] pthread_rwlock_wrlock dead lock error",
            ret);
      } else {
        throw ThreadRWException(
            "[ThreadRWLocker::WriteLock] pthread_rwlock_wrlock error", ret);
      }
    }
  }

  /**
   * @brief 尝试获取读锁（非阻塞）
   * @throw ThreadRWException 如果操作失败
   * @note 如果无法立即获取锁，会抛出异常
   */
  void TryReadLock() const {
    int ret = ::pthread_rwlock_tryrdlock(&rwlock_);
    if (ret != 0) {
      if (ret == EDEADLK) {
        throw ThreadRWException(
            "[ThreadRWLocker::TryReadLock] pthread_rwlock_tryrdlock dead lock error",
            ret);
      } else {
        throw ThreadRWException(
            "[ThreadRWLocker::TryReadLock] pthread_rwlock_tryrdlock error",
            ret);
      }
    }
  }

  /**
   * @brief 尝试获取写锁（非阻塞）
   * @throw ThreadRWException 如果操作失败
   * @note 如果无法立即获取锁，会抛出异常
   */
  void TryWriteLock() const {
    int ret = ::pthread_rwlock_trywrlock(&rwlock_);
    if (ret != 0) {
      if (ret == EDEADLK) {
        throw ThreadRWException(
            "[ThreadRWLocker::TryWriteLock] pthread_rwlock_trywrlock dead lock error",
            ret);
      } else {
        throw ThreadRWException(
            "[ThreadRWLocker::TryWriteLock] pthread_rwlock_trywrlock error",
            ret);
      }
    }
  }

  /**
   * @brief 解锁
   * @throw ThreadRWException 如果解锁失败
   */
  void Unlock() const {
    int ret = ::pthread_rwlock_unlock(&rwlock_);
    if (ret != 0) {
      throw ThreadRWException(
          "[ThreadRWLocker::Unlock] pthread_rwlock_unlock error", ret);
    }
  }

private:
  // 禁止拷贝构造和赋值操作
  ThreadRWLocker(const ThreadRWLocker&) = delete;
  ThreadRWLocker& operator=(const ThreadRWLocker&) = delete;

private:
  mutable pthread_rwlock_t rwlock_;  // POSIX读写锁
};

/**
 * @brief RAII read-lock guard for ThreadRWLocker.
 *
 * Acquires a read (shared) lock on construction; releases on destruction.
 */
using ThreadRLock = ReadLockT<ThreadRWLocker>;

/**
 * @brief RAII write-lock guard for ThreadRWLocker.
 *
 * Acquires a write (exclusive) lock on construction; releases on destruction.
 */
using ThreadWLock = WriteLockT<ThreadRWLocker>;

// Type alias: the canonical name for the read-write lock class.
using ThreadReadWrite = ThreadRWLocker;

// Compatibility aliases for legacy code
using Q_ThreadReadWrite = ThreadRWLocker;
using Q_ThreadRWLocker  = ThreadRWLocker;
using Q_ThreadRLock     = ThreadRLock;
using Q_ThreadWLock     = ThreadWLock;

}  // namespace tinylib
#endif  // !defined(linux) || ...
#endif  // TINYLIB_THREAD_RWLOCK_H
