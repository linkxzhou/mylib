#ifndef TINYLIB_THREAD_H
#define TINYLIB_THREAD_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件实现了跨平台的线程封装，提供线程创建、控制和管理功能。
// 支持线程的启动、等待、分离等操作。
//
// 主要功能：
// 1. 线程控制类（ThreadControl）
// 2. 可运行接口（Runnable）
// 3. 线程类（Thread）
// 4. 线程的启动和停止
// 5. 线程的等待和分离
// 6. 线程休眠和让步
//
// 使用注意事项：
// 1. 继承Thread类并实现run()方法
// 2. 调用start()启动线程
// 3. 使用join()等待线程结束
// 4. 使用detach()分离线程
// 5. 不要在同一线程中调用join()或detach()
// 6. 线程启动后running_标志为true
// 7. 线程安全，使用Monitor保护

#include "tinylib_exception.h"
#include "tinylib_monitor.h"
#include <cerrno>
#include <ctime>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/types.h>

namespace tinylib {

/**
 * @brief 线程控制异常类
 */
struct ThreadControlException : public Exception {
  explicit ThreadControlException(const std::string& message) 
      : Exception(message) {}
  ThreadControlException(const std::string& message, int err)
      : Exception(message, err) {}
  ~ThreadControlException() noexcept {}
};

/**
 * @brief 线程控制类
 * 
 * 提供线程的控制操作，如等待、分离、休眠等。
 */
class ThreadControl {
public:
  /**
   * @brief 默认构造函数
   */
  ThreadControl() : thread_(0) {}

  /**
   * @brief 构造函数
   * @param thread 线程ID
   */
  explicit ThreadControl(pthread_t thread) : thread_(thread) {}

  /**
   * @brief 等待线程结束
   * @throw ThreadControlException 如果在同一线程中调用或等待失败
   */
  void Join() {
    if (pthread_self() == thread_) {
      throw ThreadControlException(
          "[ThreadControl::Join] can't be called in the same thread");
    }

    void* ignore = nullptr;
    int rc = pthread_join(thread_, &ignore);
    if (rc != 0) {
      throw ThreadControlException(
          "[ThreadControl::Join] pthread_join error", rc);
    }
  }

  /**
   * @brief 分离线程
   * @throw ThreadControlException 如果在同一线程中调用或分离失败
   * @note 分离后的线程结束时会自动释放资源
   */
  void Detach() {
    if (pthread_self() == thread_) {
      throw ThreadControlException(
          "[ThreadControl::Detach] can't be called in the same thread");
    }

    int rc = pthread_detach(thread_);
    if (rc != 0) {
      throw ThreadControlException(
          "[ThreadControl::Detach] pthread_detach error", rc);
    }
  }

  /**
   * @brief 获取线程ID
   * @return 线程ID
   */
  pthread_t Id() const { return thread_; }

  /**
   * @brief 线程休眠
   * @param millisecond 休眠时间（毫秒）
   */
  static void Sleep(long millisecond) {
    struct timespec ts;
    ts.tv_sec = millisecond / 1000;
    ts.tv_nsec = (millisecond % 1000) * 1000000;
    nanosleep(&ts, nullptr);
  }

  /**
   * @brief 线程让步
   * @note 让出CPU给其他线程
   */
  static void Yield() { sched_yield(); }

private:
  pthread_t thread_;  // 线程ID
};

/**
 * @brief 可运行接口
 * 
 * 定义线程执行的接口。
 */
class Runnable {
public:
  /**
   * @brief 虚析构函数
   */
  virtual ~Runnable() {}

  /**
   * @brief 线程执行函数
   * @note 子类必须实现此方法
   */
  virtual void run() = 0;
};

/**
 * @brief 线程类
 * 
 * 封装线程的创建和管理功能。
 * 继承此类并实现run()方法来定义线程行为。
 */
class Thread : public Runnable {
public:
  /**
   * @brief 构造函数
   */
  Thread() : running_(false), tid_(0) {}

  /**
   * @brief 虚析构函数
   */
  virtual ~Thread() {}

  /**
   * @brief 启动线程
   * @return 线程控制对象
   * @throw ThreadControlException 如果线程已启动或启动失败
   */
  ThreadControl Start() {
    ThreadLock::Lock sync(lock_);

    if (running_) {
      throw ThreadControlException(
          "[Thread::Start] thread has already started");
    }

    int ret = pthread_create(&tid_, nullptr, &ThreadEntryCompat, this);

    if (ret != 0) {
      throw ThreadControlException(
          "[Thread::Start] thread start error", ret);
    }

    lock_.wait();

    return ThreadControl(tid_);
  }

  /**
   * @brief 获取线程控制对象
   * @return 线程控制对象
   */
  ThreadControl GetThreadControl() const { return ThreadControl(tid_); }

  /**
   * @brief 检查线程是否存活
   * @return true表示线程正在运行
   */
  bool IsAlive() const { return running_; }

  /**
   * @brief 获取线程ID
   * @return 线程ID
   */
  pthread_t Id() const { return tid_; }

private:
  /**
   * @brief C-compatible trampoline for pthread_create.
   *
   * pthread_create requires a `void* (*)(void*)` function pointer.
   * Casting a `void(*)(Thread*)` directly to that type is UB.
   * This wrapper provides the correct signature and delegates to ThreadEntry.
   */
  static void* ThreadEntryCompat(void* arg) {
    ThreadEntry(static_cast<Thread*>(arg));
    return nullptr;
  }

  /**
   * @brief 线程入口函数
   * @param thread 线程对象指针
   */
  static void ThreadEntry(Thread* thread) {
    thread->running_ = true;

    {
      ThreadLock::Lock sync(thread->lock_);
      thread->lock_.notifyAll();
    }

    try {
      thread->run();
    } catch (...) {
      thread->running_ = false;
      throw;
    }
    thread->running_ = false;
  }

  /**
   * @brief 线程执行函数
   * @note 子类必须实现此方法
   */
  virtual void run() = 0;

private:
  bool running_;        // 线程运行状态
  pthread_t tid_;       // 线程ID
  ThreadLock lock_;     // 线程锁
};

// Compatibility aliases for legacy code
using Q_ThreadControl           = ThreadControl;
using Q_ThreadControlException  = ThreadControlException;
using Q_Runnable                = Runnable;
using Q_Thread                  = Thread;

} // namespace tinylib
#endif
