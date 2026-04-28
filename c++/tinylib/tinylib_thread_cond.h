#ifndef TINYLIB_THREAD_COND_H
#define TINYLIB_THREAD_COND_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件封装了POSIX条件变量，用于线程间的同步和通信。
// 支持等待、通知和广播操作。
//
// 主要功能：
// 1. 条件变量的创建和销毁
// 2. 等待条件变量（wait）
// 3. 超时等待（timedWait）
// 4. 通知单个线程（signal）
// 5. 通知所有线程（broadcast）
// 6. 自动资源管理（RAII）
//
// 使用注意事项：
// 1. 必须与互斥锁配合使用
// 2. wait()会自动释放锁并等待，被唤醒后重新获取锁
// 3. timedWait()超时返回false，正常唤醒返回true
// 4. signal()唤醒一个等待线程，broadcast()唤醒所有等待线程
// 5. 避免虚假唤醒，应在循环中检查条件
// 6. 构造和析构可能抛出异常
// 7. 线程安全，但需要正确使用互斥锁

#include "tinylib_exception.h"
#include <cerrno>
#include <cstdint>
#include <iostream>
#include <pthread.h>
#include <sys/time.h>

namespace tinylib {

class ThreadMutex;

/**
 * @brief 条件变量异常类
 */
struct ThreadCondException : public Exception {
  explicit ThreadCondException(const std::string& message) 
      : Exception(message) {}
  ThreadCondException(const std::string& message, int err)
      : Exception(message, err) {}
  ~ThreadCondException() noexcept {}
};

/**
 * @brief 条件变量封装类
 * 
 * 封装POSIX条件变量，提供线程同步功能。
 * 必须与互斥锁配合使用。
 */
class ThreadCond {
public:
  /**
   * @brief 构造函数，初始化条件变量
   * @throw ThreadCondException 如果初始化失败
   */
  ThreadCond() {
    int rc = 0;
    pthread_condattr_t attr;

    rc = pthread_condattr_init(&attr);
    if (rc != 0) {
      throw ThreadCondException(
          "[ThreadCond::ThreadCond] pthread_condattr_init error", errno);
    }

    rc = pthread_cond_init(&cond_, &attr);
    if (rc != 0) {
      throw ThreadCondException(
          "[ThreadCond::ThreadCond] pthread_cond_init error", errno);
    }

    rc = pthread_condattr_destroy(&attr);
    if (rc != 0) {
      throw ThreadCondException(
          "[ThreadCond::ThreadCond] pthread_condattr_destroy error", errno);
    }
  }

  /**
   * @brief 析构函数，销毁条件变量
   */
  ~ThreadCond() {
    int rc = pthread_cond_destroy(&cond_);
    if (rc != 0) {
      std::cerr << "[ThreadCond::~ThreadCond] pthread_cond_destroy error: "
                << std::string(strerror(rc)) << std::endl;
    }
  }

  /**
   * @brief 通知一个等待线程
   * @throw ThreadCondException 如果操作失败
   */
  void signal() {
    int rc = pthread_cond_signal(&cond_);
    if (rc != 0) {
      throw ThreadCondException(
          "[ThreadCond::signal] pthread_cond_signal error", errno);
    }
  }

  /**
   * @brief 通知所有等待线程
   * @throw ThreadCondException 如果操作失败
   */
  void broadcast() {
    int rc = pthread_cond_broadcast(&cond_);
    if (rc != 0) {
      throw ThreadCondException(
          "[ThreadCond::broadcast] pthread_cond_broadcast error", errno);
    }
  }

  /**
   * @brief 计算绝对超时时间
   * @param millisecond 相对超时时间（毫秒）
   * @return 绝对超时时间
   */
  timespec AbsTime(int millisecond) const {
    struct timeval tv;

    // 获取当前时间
    gettimeofday(&tv, nullptr);

    // 计算绝对时间（微秒）
    int64_t total_usec = 
        static_cast<int64_t>(tv.tv_sec) * 1000000 + 
        tv.tv_usec + 
        static_cast<int64_t>(millisecond) * 1000;

    tv.tv_sec = total_usec / 1000000;
    tv.tv_usec = total_usec % 1000000;

    timespec ts;
    ts.tv_sec = tv.tv_sec;
    ts.tv_nsec = tv.tv_usec * 1000;

    return ts;
  }

  /**
   * @brief 等待条件变量
   * @tparam Mutex 互斥锁类型
   * @param mutex 互斥锁引用
   * @throw ThreadCondException 如果等待失败
   * @note 会自动释放锁并等待，被唤醒后重新获取锁
   */
  template <typename Mutex>
  void wait(const Mutex& mutex) const {
    int count = mutex.count();
    int rc = pthread_cond_wait(&cond_, &mutex.get_raw_mutex());
    mutex.count(count);
    if (rc != 0) {
      throw ThreadCondException(
          "[ThreadCond::wait] pthread_cond_wait error", errno);
    }
  }

  /**
   * @brief 超时等待条件变量
   * @tparam Mutex 互斥锁类型
   * @param mutex 互斥锁引用
   * @param millisecond 超时时间（毫秒）
   * @return true表示被正常唤醒，false表示超时
   * @throw ThreadCondException 如果等待失败（非超时）
   */
  template <typename Mutex>
  bool timedWait(const Mutex& mutex, int millisecond) const {
    int count = mutex.count();

    timespec ts = AbsTime(millisecond);

    int rc = pthread_cond_timedwait(&cond_, &mutex.get_raw_mutex(), &ts);

    mutex.count(count);

    if (rc != 0) {
      if (rc != ETIMEDOUT) {
        throw ThreadCondException(
            "[ThreadCond::timedWait] pthread_cond_timedwait error", errno);
      }
      return false;
    }
    return true;
  }

private:
  // 禁止拷贝构造和赋值操作
  ThreadCond(const ThreadCond&) = delete;
  ThreadCond& operator=(const ThreadCond&) = delete;

private:
  mutable pthread_cond_t cond_;  // POSIX条件变量
};

// Compatibility aliases for legacy code
using Q_ThreadCond          = ThreadCond;
using Q_ThreadCondException = ThreadCondException;

}  // namespace tinylib

#endif  // TINYLIB_THREAD_COND_H
