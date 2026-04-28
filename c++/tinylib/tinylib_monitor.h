#ifndef TINYLIB_MONITOR_H
#define TINYLIB_MONITOR_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件实现了监视器（Monitor）模式，结合了互斥锁和条件变量。
// 提供了线程同步的高层抽象，简化线程间的通信。
//
// 主要功能：
// 1. 结合互斥锁和条件变量的监视器模式
// 2. 支持wait()等待和notify()通知机制
// 3. 支持超时等待（timedWait）
// 4. 支持通知单个线程或所有线程
// 5. 自动管理通知计数
// 6. 支持尝试加锁（tryLock）
//
// 使用注意事项：
// 1. 使用Lock或TryLock类型别名进行RAII风格的锁管理
// 2. wait()会自动释放锁并等待，被唤醒后重新获取锁
// 3. notify()在解锁时才会真正唤醒等待线程
// 4. notifyAll()会唤醒所有等待线程
// 5. timedWait()超时返回false，正常唤醒返回true
// 6. 不要直接调用lock()/unlock()，使用Lock/TryLock类
// 7. 支持递归锁和非递归锁两种模式

#include "tinylib_thread_cond.h"
#include "tinylib_thread_mutex.h"

namespace tinylib {

/**
 * @brief 监视器模式实现
 * @tparam T 互斥锁类型
 * @tparam P 条件变量类型
 * 
 * 结合互斥锁和条件变量，提供线程同步的高层抽象。
 * 支持等待、通知和超时等待功能。
 */
template <class T, class P> 
class Monitor {
public:
  using Lock = LockT<Monitor<T, P>>;      // RAII风格的锁类型
  using TryLock = TryLockT<Monitor<T, P>>; // RAII风格的尝试锁类型

  /**
   * @brief 默认构造函数
   */
  Monitor() : notify_count_(0) {}

  /**
   * @brief 虚析构函数
   */
  virtual ~Monitor() {}

  /**
   * @brief 加锁
   * @note 通常不直接调用，使用Lock类型别名
   */
  void lock() const {
    mutex_.lock();
    notify_count_ = 0;
  }

  /**
   * @brief 解锁
   * @note 解锁时会自动处理待处理的通知
   */
  void unlock() const {
    NotifyImpl(notify_count_);
    mutex_.unlock();
  }

  /**
   * @brief 尝试加锁
   * @return true表示成功获取锁
   * @note 通常不直接调用，使用TryLock类型别名
   */
  bool tryLock() const {
    bool result = mutex_.tryLock();
    if (result) {
      notify_count_ = 0;
    }
    return result;
  }

  /**
   * @brief 等待条件变量
   * @note 会自动释放锁并等待，被唤醒后重新获取锁
   * @note 调用前必须已经持有锁
   */
  void wait() const {
    NotifyImpl(notify_count_);

    try {
      cond_.wait(mutex_);
    } catch (...) {
      notify_count_ = 0;
      throw;
    }

    notify_count_ = 0;
  }

  /**
   * @brief 超时等待条件变量
   * @param millisecond 超时时间（毫秒）
   * @return true表示被正常唤醒，false表示超时
   * @note 会自动释放锁并等待，被唤醒或超时后重新获取锁
   */
  bool timedWait(int millisecond) const {
    NotifyImpl(notify_count_);

    bool result = false;

    try {
      result = cond_.timedWait(mutex_, millisecond);
    } catch (...) {
      notify_count_ = 0;
      throw;
    }

    notify_count_ = 0;
    return result;
  }

  /**
   * @brief 通知一个等待线程
   * @note 实际的通知在unlock()时执行
   * @note 可以多次调用，会累加通知次数
   */
  void notify() {
    if (notify_count_ != -1) {
      ++notify_count_;
    }
  }

  /**
   * @brief 通知所有等待线程
   * @note 实际的通知在unlock()时执行
   */
  void notifyAll() { 
    notify_count_ = -1; 
  }

private:
  /**
   * @brief 实际执行通知操作
   * @param count 通知次数，-1表示通知所有
   */
  void NotifyImpl(int count) const {
    if (count != 0) {
      if (count == -1) {
        // 广播通知所有等待线程
        cond_.broadcast();
        return;
      } else {
        // 通知指定数量的等待线程
        while (count > 0) {
          cond_.signal();
          --count;
        }
      }
    }
  }

  // 禁止拷贝构造和赋值操作
  Monitor(const Monitor&) = delete;
  Monitor& operator=(const Monitor&) = delete;

private:
  mutable int notify_count_;  // 待通知次数，-1表示通知所有
  mutable P cond_;            // 条件变量
  T mutex_;                   // 互斥锁
};

// 类型别名：使用非递归互斥锁的监视器
using ThreadLock = Monitor<ThreadMutex, ThreadCond>;

// 类型别名：使用递归互斥锁的监视器
using ThreadRecLock = Monitor<ThreadRecMutex, ThreadCond>;

// Compatibility aliases for legacy code
template <class T, class P> using Q_Monitor = Monitor<T, P>;
using Q_ThreadLock = ThreadLock;
using Q_ThreadRecLock = ThreadRecLock;

} // namespace tinylib
#endif
