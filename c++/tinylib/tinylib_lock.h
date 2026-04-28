#ifndef TINYLIB_LOCK_H
#define TINYLIB_LOCK_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件提供了RAII风格的锁封装类，用于自动管理互斥锁的生命周期。
// 支持普通锁、尝试锁和读写锁的封装。
//
// 主要功能：
// 1. LockT - RAII风格的互斥锁封装
// 2. TryLockT - RAII风格的尝试锁封装
// 3. EmptyMutex - 空互斥锁（无操作）
// 4. ReadLockT - RAII风格的读锁封装
// 5. WriteLockT - RAII风格的写锁封装
// 6. 自动加锁和解锁，防止忘记释放锁
//
// 使用注意事项：
// 1. 所有锁类都使用RAII机制，构造时加锁，析构时解锁
// 2. 不要手动调用unlock，让析构函数自动处理
// 3. 可以使用acquire()和release()手动控制锁状态
// 4. TryLockT在构造时尝试加锁，可能失败
// 5. 读写锁需要配合支持ReadLock/WriteLock的互斥锁使用
// 6. 禁止拷贝构造和赋值操作，防止锁的意外释放
// 7. 使用acquired()检查锁是否已获取

#include "tinylib_exception.h"
#include <cerrno>
#include <stdexcept>
#include <string>

namespace tinylib {

/**
 * @brief 锁异常类
 */
struct LockException : public Exception {
  explicit LockException(const std::string& message) 
      : Exception(message) {}
  LockException(const std::string& message, int err) 
      : Exception(message, err) {}
  ~LockException() noexcept {}
};

/**
 * @brief RAII风格的互斥锁封装类
 * @tparam T 互斥锁类型
 * 
 * 构造时自动加锁，析构时自动解锁。
 * 支持手动控制锁的获取和释放。
 */
template <typename T> 
class LockT {
public:
  /**
   * @brief 构造函数，自动加锁
   * @param mutex 互斥锁引用
   */
  explicit LockT(const T& mutex) : mutex_(mutex), acquired_(false) {
    mutex_.lock();
    acquired_ = true;
  }

  /**
   * @brief 析构函数，自动解锁
   */
  virtual ~LockT() {
    if (acquired_) {
      mutex_.unlock();
    }
  }

  /**
   * @brief 手动获取锁
   * @throw LockException 如果已经持有锁
   */
  void Acquire() const {
    if (acquired_) {
      throw LockException("thread has locked!");
    }
    mutex_.lock();
    acquired_ = true;
  }

  /**
   * @brief 尝试获取锁
   * @return true表示成功获取锁，false表示失败
   */
  bool TryAcquire() const {
    acquired_ = mutex_.tryLock();
    return acquired_;
  }

  /**
   * @brief 手动释放锁
   * @throw LockException 如果未持有锁
   */
  void Release() const {
    if (!acquired_) {
      throw LockException("thread hasn't been locked!");
    }
    mutex_.unlock();
    acquired_ = false;
  }

  /**
   * @brief 检查是否已获取锁
   * @return true表示已获取锁
   */
  bool Acquired() const { return acquired_; }

protected:
  /**
   * @brief 保护构造函数，用于TryLockT
   * @param mutex 互斥锁引用
   * @param try_lock 是否尝试加锁
   */
  LockT(const T& mutex, bool try_lock) : mutex_(mutex), acquired_(false) {
    if (try_lock) {
      acquired_ = mutex_.tryLock();
    }
  }

private:
  // 禁止拷贝构造和赋值操作
  LockT(const LockT&) = delete;
  LockT& operator=(const LockT&) = delete;

protected:
  const T& mutex_;        // 互斥锁引用
  mutable bool acquired_; // 是否已获取锁
};

/**
 * @brief RAII风格的尝试锁封装类
 * @tparam T 互斥锁类型
 * 
 * 构造时尝试加锁，可能失败。
 * 使用Acquired()检查是否成功获取锁。
 */
template <typename T> 
class TryLockT : public LockT<T> {
public:
  /**
   * @brief 构造函数，尝试加锁
   * @param mutex 互斥锁引用
   */
  explicit TryLockT(const T& mutex) : LockT<T>(mutex, true) {}
};

/**
 * @brief 空互斥锁（无操作）
 * 
 * 提供与互斥锁相同的接口，但不执行任何操作。
 * 用于模板代码中需要禁用锁的场景。
 */
class EmptyMutex {
public:
  /**
   * @brief 加锁（无操作）
   * @return 总是返回0
   */
  int lock() const { return 0; }

  /**
   * @brief 解锁（无操作）
   * @return 总是返回0
   */
  int unlock() const { return 0; }

  /**
   * @brief 尝试加锁（无操作）
   * @return 总是返回true
   */
  bool trylock() const { return true; }
};

/**
 * @brief RAII风格的读锁封装类
 * @tparam T 读写锁类型
 * 
 * 构造时自动获取读锁，析构时自动释放。
 * 多个线程可以同时持有读锁。
 */
template <typename T> 
class ReadLockT {
public:
  /**
   * @brief 构造函数，自动获取读锁
   * @param rw_lock 读写锁引用
   */
  explicit ReadLockT(T& rw_lock) 
      : rw_lock_(rw_lock), acquired_(false) {
    rw_lock_.ReadLock();
    acquired_ = true;
  }

  /**
   * @brief 析构函数，自动释放读锁
   */
  ~ReadLockT() {
    if (acquired_) {
      rw_lock_.Unlock();
    }
  }

private:
  // 禁止拷贝构造和赋值操作
  ReadLockT(const ReadLockT&) = delete;
  ReadLockT& operator=(const ReadLockT&) = delete;

private:
  const T& rw_lock_;      // 读写锁引用
  mutable bool acquired_; // 是否已获取锁
};

/**
 * @brief RAII风格的写锁封装类
 * @tparam T 读写锁类型
 * 
 * 构造时自动获取写锁，析构时自动释放。
 * 写锁是排他的，持有写锁时其他线程无法获取读锁或写锁。
 */
template <typename T> 
class WriteLockT {
public:
  /**
   * @brief 构造函数，自动获取写锁
   * @param rw_lock 读写锁引用
   */
  explicit WriteLockT(T& rw_lock) 
      : rw_lock_(rw_lock), acquired_(false) {
    rw_lock_.WriteLock();
    acquired_ = true;
  }

  /**
   * @brief 析构函数，自动释放写锁
   */
  ~WriteLockT() {
    if (acquired_) {
      rw_lock_.Unlock();
    }
  }

private:
  // 禁止拷贝构造和赋值操作
  WriteLockT(const WriteLockT&) = delete;
  WriteLockT& operator=(const WriteLockT&) = delete;

private:
  const T& rw_lock_;      // 读写锁引用
  mutable bool acquired_; // 是否已获取锁
};

// Compatibility aliases for legacy code
template <typename T> using Q_LockT = LockT<T>;
template <typename T> using Q_TryLockT = TryLockT<T>;
template <typename T> using Q_ReadLockT = ReadLockT<T>;
template <typename T> using Q_WriteLockT = WriteLockT<T>;
using Q_EmptyMutex = EmptyMutex;

} // namespace tinylib
#endif
