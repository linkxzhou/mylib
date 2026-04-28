#ifndef TINYLIB_TIMEOUT_QUEUE_H
#define TINYLIB_TIMEOUT_QUEUE_H

// Copyright (c) 2025 tinylib
//
// 本文件实现了带超时功能的队列，用于管理有时效性的数据。
// 支持按时间自动清理过期数据，支持按ID快速查找和删除。
//
// 主要功能：
// 1. 带超时机制的队列管理
// 2. 支持按唯一ID存取数据
// 3. 自动清理超时数据
// 4. 支持pop操作（FIFO）
// 5. 支持批量交换数据
// 6. 线程安全（使用互斥锁保护）
//
// 使用注意事项：
// 1. 模板参数T通常为指针类型
// 2. 需要定期调用timeout()清理过期数据
// 3. 使用generateId()生成唯一ID
// 4. push时需要提供唯一ID，重复ID会失败
// 5. 线程安全，内部使用互斥锁保护
// 6. 超时时间单位为毫秒
// 7. 使用hash_map实现O(1)查找性能

#include "tinylib_autoptr.h"
#include "tinylib_functor.h"
#include "tinylib_monitor.h"
#include "tinylib_timeprovider.h"
#include <cassert>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <iostream>
#include <list>

namespace tinylib {

/**
 * @brief 超时队列类
 * @tparam T 元素类型，通常为指针类型
 * 
 * 带超时机制的队列，支持按ID快速查找和自动清理过期数据。
 * 线程安全，使用互斥锁保护所有操作。
 */
template <class T>
class TimeoutQueue : public ThreadMutex, public HandleBase {
public:
  struct PtrInfo;
  struct NodeInfo;

  using DataType = std::unordered_map<uint32_t, PtrInfo>;  // 数据存储类型
  using TimeType = std::list<NodeInfo>;                      // 时间队列类型
  using DataFunctor = Functor<void, TL::TYPELIST_1(T&)>;  // 数据处理函数类型

  /**
   * @brief 指针信息结构
   */
  struct PtrInfo {
    T ptr;                              // 数据指针
    typename TimeType::iterator time_iter;  // 时间队列迭代器
  };

  /**
   * @brief 节点信息结构
   */
  struct NodeInfo {
    bool has_poped;                     // 是否已弹出
    int64_t create_time;                // 创建时间（毫秒）
    typename DataType::iterator data_iter;  // 数据迭代器
  };

  /**
   * @brief 构造函数
   * @param timeout 超时时间（毫秒），默认5秒
   * @param size 初始容量，默认100
   */
  TimeoutQueue(int timeout = 5 * 1000, size_t size = 100)
      : uniq_id_(0), timeout_(timeout) {
    first_no_pop_iter_ = time_.end();
    data_.reserve(size);
  }

  /**
   * @brief 生成唯一ID
   * @return 唯一ID
   */
  uint32_t GenerateId();

  /**
   * @brief 获取指定ID的数据
   * @param uniq_id 唯一ID
   * @param erase 是否删除，默认true
   * @return 数据
   */
  T Get(uint32_t uniq_id, bool erase = true);

  /**
   * @brief 删除指定ID的数据
   * @param uniq_id 唯一ID
   * @return 被删除的数据
   */
  T Erase(uint32_t uniq_id);

  /**
   * @brief 推入数据
   * @param ptr 数据
   * @param uniq_id 唯一ID
   * @return true表示成功
   */
  bool Push(T& ptr, uint32_t uniq_id);

  /**
   * @brief 清理超时数据
   */
  void Timeout();

  /**
   * @brief 清理超时数据并对每个超时数据执行回调
   * @param df 数据处理函数
   */
  void Timeout(DataFunctor& df);

  /**
   * @brief 弹出队头数据
   * @return 数据
   */
  T Pop();

  /**
   * @brief 弹出队头数据
   * @param element 输出参数，存储弹出的数据
   * @return true表示成功弹出
   */
  bool Pop(T& element);

  /**
   * @brief 交换队列数据
   * @param queue 要交换的队列
   * @return true表示成功交换
   */
  bool Swap(std::deque<T>& queue);

  /**
   * @brief 设置超时时间
   * @param timeout 超时时间（毫秒）
   */
  void SetTimeout(int timeout) { timeout_ = timeout; }

  /**
   * @brief 获取队列大小
   * @return 队列中的元素数量
   */
  size_t Size() const {
    LockT<ThreadMutex> lock(*this);
    return data_.size();
  }

private:
  uint32_t uniq_id_;                          // 唯一ID生成器
  time_t timeout_;                            // 超时时间（毫秒）
  DataType data_;                             // 数据存储
  TimeType time_;                             // 时间队列
  typename TimeType::iterator first_no_pop_iter_;  // 第一个未弹出的迭代器
};

// 实现部分

template <typename T>
T TimeoutQueue<T>::Get(uint32_t uniq_id, bool erase) {
  LockT<ThreadMutex> lock(*this);

  typename DataType::iterator it = data_.find(uniq_id);

  if (it == data_.end()) {
    return T();
  }

  T ptr = it->second.ptr;

  if (erase) {
    if (first_no_pop_iter_ == it->second.time_iter) {
      ++first_no_pop_iter_;
    }
    time_.erase(it->second.time_iter);
    data_.erase(it);
  }

  return ptr;
}

template <typename T>
uint32_t TimeoutQueue<T>::GenerateId() {
  LockT<ThreadMutex> lock(*this);

  while (++uniq_id_ == 0) {
    // 跳过0，确保ID非零
  }

  return uniq_id_;
}

template <typename T>
bool TimeoutQueue<T>::Push(T& ptr, uint32_t uniq_id) {
  LockT<ThreadMutex> lock(*this);

  PtrInfo pi;
  pi.ptr = ptr;

  std::pair<typename DataType::iterator, bool> result =
      data_.insert(std::make_pair(uniq_id, pi));

  if (!result.second) {
    return false;  // ID已存在
  }

  typename DataType::iterator it = result.first;

  NodeInfo ni;
  struct timeval tv;
  TimeProvider::GetInstance()->GetNow(&tv);

  ni.create_time = tv.tv_sec * static_cast<int64_t>(1000) + tv.tv_usec / 1000;
  ni.data_iter = it;
  ni.has_poped = false;

  time_.push_back(ni);

  typename TimeType::iterator tmp = time_.end();
  --tmp;

  it->second.time_iter = tmp;

  if (first_no_pop_iter_ == time_.end()) {
    first_no_pop_iter_ = tmp;
  }

  return true;
}

template <typename T>
void TimeoutQueue<T>::Timeout() {
  struct timeval tv;
  TimeProvider::GetInstance()->GetNow(&tv);

  while (true) {
    LockT<ThreadMutex> lock(*this);

    typename TimeType::iterator it = time_.begin();

    if (it != time_.end() &&
        tv.tv_sec * static_cast<int64_t>(1000) + tv.tv_usec / 1000 - 
            it->create_time > timeout_) {
      data_.erase(it->data_iter);

      if (first_no_pop_iter_ == it) {
        ++first_no_pop_iter_;
      }
      time_.erase(it);
    } else {
      break;
    }
  }
}

template <typename T>
void TimeoutQueue<T>::Timeout(DataFunctor& df) {
  struct timeval tv;
  TimeProvider::GetInstance()->GetNow(&tv);
  
  while (true) {
    T ptr = T();

    {
      LockT<ThreadMutex> lock(*this);

      typename TimeType::iterator it = time_.begin();

      if (it != time_.end() &&
          tv.tv_sec * static_cast<int64_t>(1000) + tv.tv_usec / 1000 - 
              it->create_time > timeout_) {
        ptr = (*it->data_iter).second.ptr;

        data_.erase(it->data_iter);

        if (first_no_pop_iter_ == it) {
          ++first_no_pop_iter_;
        }
        time_.erase(it);
      } else {
        break;
      }
    }

    try {
      df(ptr);
    } catch (...) {
      // 忽略回调异常
    }
  }
}

template <typename T>
T TimeoutQueue<T>::Erase(uint32_t uniq_id) {
  LockT<ThreadMutex> lock(*this);

  typename DataType::iterator it = data_.find(uniq_id);

  if (it == data_.end()) {
    return T();
  }

  T ptr = it->second.ptr;

  if (first_no_pop_iter_ == it->second.time_iter) {
    ++first_no_pop_iter_;
  }
  time_.erase(it->second.time_iter);
  data_.erase(it);

  return ptr;
}

template <typename T>
T TimeoutQueue<T>::Pop() {
  T ptr = T();
  return Pop(ptr) ? ptr : T();
}

template <typename T>
bool TimeoutQueue<T>::Pop(T& element) {
  LockT<ThreadMutex> lock(*this);

  if (time_.empty()) {
    return false;
  }

  typename TimeType::iterator it = time_.begin();

  if (it->has_poped) {
    it = first_no_pop_iter_;
  }

  if (it == time_.end()) {
    return false;
  }

  assert(!it->has_poped);

  element = it->data_iter->second.ptr;
  it->has_poped = true;

  first_no_pop_iter_ = it;
  ++first_no_pop_iter_;

  return true;
}

template <typename T>
bool TimeoutQueue<T>::Swap(std::deque<T>& queue) {
  LockT<ThreadMutex> lock(*this);

  if (time_.empty()) {
    return false;
  }

  typename TimeType::iterator it = time_.begin();

  while (it != time_.end()) {
    if (it->has_poped) {
      it = first_no_pop_iter_;
    }

    if (it == time_.end()) {
      break;
    }

    assert(!it->has_poped);

    T ptr = it->data_iter->second.ptr;
    it->has_poped = true;

    first_no_pop_iter_ = it;
    ++first_no_pop_iter_;

    queue.push_back(ptr);
    ++it;
  }

  if (queue.empty()) {
    return false;
  }

  return true;
}

// Compatibility aliases for legacy code
template <typename T>
using Q_TimeoutQueue = TimeoutQueue<T>;

}  // namespace tinylib
#endif  // TINYLIB_TIMEOUT_QUEUE_H
