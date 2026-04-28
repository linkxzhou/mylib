#ifndef TINYLIB_THREAD_MUTEX_H
#define TINYLIB_THREAD_MUTEX_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件实现了线程互斥锁，包括普通互斥锁和递归互斥锁。
// 用于线程间的互斥同步。
//
// 主要功能：
// 1. 普通互斥锁（ThreadMutex）
// 2. 递归互斥锁（ThreadRecMutex）
// 3. 加锁和解锁操作
// 4. 尝试加锁（非阻塞）
// 5. 死锁检测
// 6. 自动资源管理（RAII）
//
// 使用注意事项：
// 1. ThreadMutex不支持递归加锁，同一线程重复加锁会死锁
// 2. ThreadRecMutex支持递归加锁，同一线程可多次加锁
// 3. 使用PTHREAD_MUTEX_ERRORCHECK类型，可检测死锁
// 4. 使用RAII风格的锁保护类（Lock、TryLock）
// 5. 构造和析构可能抛出异常
// 6. 线程安全，但需要正确使用
// 7. 与ThreadCond配合使用实现条件变量

#include "tinylib_lock.h"
#include <cassert>
#include <cerrno>
#include <cstring>
#include <iostream>
#include <pthread.h>

namespace tinylib {

class ThreadCond;

/**
 * @brief 线程互斥锁异常类
 */
struct ThreadMutexException : public LockException {
  explicit ThreadMutexException(const std::string& message) 
      : LockException(message) {}
  ThreadMutexException(const std::string& message, int err)
      : LockException(message, err) {}
  ~ThreadMutexException() noexcept {}
};

/**
 * @brief 线程互斥锁类
 * 
 * 封装POSIX互斥锁，提供线程间的互斥同步功能。
 * 不支持递归加锁，但可检测死锁。
 */
class ThreadMutex {
public:
  /**
   * @brief 构造函数，初始化互斥锁
   * @throw ThreadMutexException 如果初始化失败
   */
  ThreadMutex() {
    int rc = 0;
    pthread_mutexattr_t attr;
    rc = pthread_mutexattr_init(&attr);
    assert(rc == 0);

    rc = pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_ERRORCHECK);
    assert(rc == 0);

    rc = pthread_mutex_init(&mutex_, &attr);
    assert(rc == 0);

    rc = pthread_mutexattr_destroy(&attr);
    assert(rc == 0);

    if (rc != 0) {
      throw ThreadMutexException(
          "[ThreadMutex::ThreadMutex] pthread_mutexattr_init error", rc);
    }
  }

  /**
   * @brief 析构函数，销毁互斥锁
   */
  virtual ~ThreadMutex() {
    int rc = pthread_mutex_destroy(&mutex_);
    if (rc != 0) {
      std::cerr << "[ThreadMutex::~ThreadMutex] pthread_mutex_destroy error: "
                << std::string(strerror(rc)) << std::endl;
    }
  }

  /**
   * @brief 加锁
   * @throw ThreadMutexException 如果加锁失败或检测到死锁
   */
  void lock() const {
    int rc = pthread_mutex_lock(&mutex_);
    if (rc != 0) {
      if (rc == EDEADLK) {
        throw ThreadMutexException(
            "[ThreadMutex::lock] pthread_mutex_lock dead lock error", rc);
      } else {
        throw ThreadMutexException(
            "[ThreadMutex::lock] pthread_mutex_lock error", rc);
      }
    }
  }

  /**
   * @brief 尝试加锁（非阻塞）
   * @return true表示成功获取锁
   * @throw ThreadMutexException 如果操作失败（非EBUSY错误）
   */
  bool tryLock() const {
    int rc = pthread_mutex_trylock(&mutex_);
    if (rc != 0 && rc != EBUSY) {
      if (rc == EDEADLK) {
        throw ThreadMutexException(
            "[ThreadMutex::tryLock] pthread_mutex_trylock dead lock error",
            rc);
      } else {
        throw ThreadMutexException(
            "[ThreadMutex::tryLock] pthread_mutex_trylock error", rc);
      }
    }
    return (rc == 0);
  }

  /**
   * @brief 解锁
   * @throw ThreadMutexException 如果解锁失败
   */
  void unlock() const {
    int rc = pthread_mutex_unlock(&mutex_);
    if (rc != 0) {
      throw ThreadMutexException(
          "[ThreadMutex::unlock] pthread_mutex_unlock error", rc);
    }
  }

  /**
   * @brief 检查是否会解锁
   * @return 总是返回true
   */
  bool willUnlock() const { return true; }

  /**
   * @brief 获取底层pthread_mutex_t的引用（仅供ThreadCond使用）
   * @return pthread_mutex_t的引用
   */
  pthread_mutex_t& get_raw_mutex() const { return mutex_; }

private:
  // 禁止拷贝构造和赋值操作
  ThreadMutex(const ThreadMutex&) = delete;
  ThreadMutex& operator=(const ThreadMutex&) = delete;

  /**
   * @brief 获取锁计数
   * @return 锁计数
   */
  int count() const { return 0; }

  /**
   * @brief 设置锁计数
   * @param c 锁计数
   */
  void count(int c) const {}

  friend class ThreadCond;

private:
  mutable pthread_mutex_t mutex_;  // POSIX互斥锁
};

/**
 * @brief 递归互斥锁类
 * 
 * 封装POSIX递归互斥锁，支持同一线程多次加锁。
 * 需要相同次数的解锁才能释放锁。
 */
class ThreadRecMutex {
public:
  /**
   * @brief 构造函数，初始化递归互斥锁
   * @throw ThreadMutexException 如果初始化失败
   */
  ThreadRecMutex() : count_(0) {
    int rc = 0;
    pthread_mutexattr_t attr;
    
    rc = pthread_mutexattr_init(&attr);
    if (rc != 0) {
      throw ThreadMutexException(
          "[ThreadRecMutex::ThreadRecMutex] pthread_mutexattr_init error",
          rc);
    }
    
    rc = pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    if (rc != 0) {
      throw ThreadMutexException(
          "[ThreadRecMutex::ThreadRecMutex] pthread_mutexattr_settype error",
          rc);
    }

    rc = pthread_mutex_init(&mutex_, &attr);
    if (rc != 0) {
      throw ThreadMutexException(
          "[ThreadRecMutex::ThreadRecMutex] pthread_mutex_init error", rc);
    }

    rc = pthread_mutexattr_destroy(&attr);
    if (rc != 0) {
      throw ThreadMutexException(
          "[ThreadRecMutex::ThreadRecMutex] pthread_mutexattr_destroy error",
          rc);
    }
  }

  /**
   * @brief 析构函数，销毁递归互斥锁
   */
  virtual ~ThreadRecMutex() {
    while (count_) {
      unlock();
    }

    int rc = pthread_mutex_destroy(&mutex_);
    if (rc != 0) {
      std::cerr << "[ThreadRecMutex::~ThreadRecMutex] pthread_mutex_destroy "
                   "error: "
                << std::string(strerror(rc)) << std::endl;
    }
  }

  /**
   * @brief 加锁
   * @return 0表示成功
   * @throw ThreadMutexException 如果加锁失败
   * @note 支持递归加锁，同一线程可多次加锁
   */
  int lock() const {
    int rc = pthread_mutex_lock(&mutex_);
    if (rc != 0) {
      throw ThreadMutexException(
          "[ThreadRecMutex::lock] pthread_mutex_lock error", rc);
    }

    if (++count_ > 1) {
      rc = pthread_mutex_unlock(&mutex_);
      assert(rc == 0);
    }

    return rc;
  }

  /**
   * @brief 解锁
   * @return 0表示成功
   * @note 需要与加锁次数相同的解锁次数
   */
  int unlock() const {
    if (--count_ == 0) {
      int rc = pthread_mutex_unlock(&mutex_);
      return rc;
    }
    return 0;
  }

  /**
   * @brief 尝试加锁（非阻塞）
   * @return true表示成功获取锁
   * @throw ThreadMutexException 如果操作失败（非EBUSY错误）
   */
  bool tryLock() const {
    int rc = pthread_mutex_trylock(&mutex_);
    if (rc != 0) {
      if (rc != EBUSY) {
        throw ThreadMutexException(
            "[ThreadRecMutex::tryLock] pthread_mutex_trylock error", rc);
      }
    } else if (++count_ > 1) {
      rc = pthread_mutex_unlock(&mutex_);
      if (rc != 0) {
        throw ThreadMutexException(
            "[ThreadRecMutex::tryLock] pthread_mutex_unlock error", rc);
      }
    }
    return (rc == 0);
  }

  /**
   * @brief 检查是否会解锁
   * @return true表示下次unlock会释放锁
   */
  bool willUnlock() const { return count_ == 1; }

private:
  friend class ThreadCond;

  /**
   * @brief 获取锁计数
   * @return 锁计数
   */
  int count() const {
    int c = count_;
    count_ = 0;
    return c;
  }

  /**
   * @brief 设置锁计数
   * @param c 锁计数
   */
  void count(int c) const { count_ = c; }

  /**
   * @brief 获取底层pthread_mutex_t的引用（仅供ThreadCond使用）
   * @return pthread_mutex_t的引用
   */
  pthread_mutex_t& get_raw_mutex() const { return mutex_; }

private:
  mutable pthread_mutex_t mutex_;  // POSIX互斥锁
  mutable int count_;              // 递归计数
};

// Compatibility aliases for legacy code
using Q_ThreadMutex          = ThreadMutex;
using Q_ThreadRecMutex       = ThreadRecMutex;
using Q_ThreadMutexException = ThreadMutexException;

} // namespace tinylib
#endif
