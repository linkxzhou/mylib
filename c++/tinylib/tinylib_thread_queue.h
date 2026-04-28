#ifndef TINYLIB_THREAD_QUEUE_H
#define TINYLIB_THREAD_QUEUE_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件实现了线程安全的队列，用于线程间的数据交换。
// 支持阻塞和非阻塞操作，支持超时等待。
//
// 主要功能：
// 1. 线程安全的队列操作
// 2. 支持阻塞式出队（pop_front）
// 3. 支持超时等待
// 4. 支持批量入队和出队
// 5. 支持队头和队尾操作
// 6. 支持队列交换（swap）
//
// 使用注意事项：
// 1. 线程安全，使用Monitor保护
// 2. pop_front()可以阻塞等待，传入-1表示无限等待
// 3. 传入0表示非阻塞，立即返回
// 4. push操作会自动通知等待的线程
// 5. 使用notifyT()可以唤醒所有等待线程
// 6. swap()可以高效地批量获取数据
// 7. 默认使用std::deque作为底层容器

#include "tinylib_monitor.h"
#include <cassert>
#include <deque>
#include <vector>

namespace tinylib {

/**
 * @brief 线程安全队列
 * @tparam T 元素类型
 * @tparam D 底层容器类型，默认为std::deque
 * 
 * 线程安全的队列实现，支持阻塞和非阻塞操作。
 */
template <typename T, typename D = std::deque<T>>
class ThreadQueue : protected ThreadLock {
public:
  /**
   * @brief 构造函数
   */
  ThreadQueue() : size_(0) {}

public:
  using QueueType = D;  // 队列类型

  /**
   * @brief 从队头弹出元素
   * @param element 输出参数，存储弹出的元素
   * @param millisecond 超时时间（毫秒），0表示不等待，-1表示无限等待
   * @return true表示成功弹出元素
   */
  bool PopFront(T& element, size_t millisecond = 0);

  /**
   * @brief 通知所有等待线程
   */
  void NotifyAll();

  /**
   * @brief 在队尾插入元素
   * @param element 要插入的元素
   */
  void PushBack(const T& element);

  /**
   * @brief 在队尾批量插入元素
   * @param queue 要插入的队列
   */
  void PushBack(const QueueType& queue);

  /**
   * @brief 在队头插入元素
   * @param element 要插入的元素
   */
  void PushFront(const T& element);

  /**
   * @brief 在队头批量插入元素
   * @param queue 要插入的队列
   */
  void PushFront(const QueueType& queue);

  /**
   * @brief 交换队列内容
   * @param queue 要交换的队列
   * @param millisecond 超时时间（毫秒）
   * @return true表示成功交换
   */
  bool Swap(QueueType& queue, size_t millisecond = 0);

  /**
   * @brief 获取队列大小
   * @return 队列中的元素数量
   */
  size_t Size() const;

  /**
   * @brief 清空队列
   */
  void Clear();

  /**
   * @brief 检查队列是否为空
   * @return true表示队列为空
   */
  bool Empty() const;

private:
  QueueType queue_;  // 底层队列
  size_t size_;      // 队列大小
};

// 实现部分

template <typename T, typename D>
bool ThreadQueue<T, D>::PopFront(T& element, size_t millisecond) {
  Lock lock(*this);

  if (queue_.empty()) {
    if (millisecond == 0) {
      return false;
    }
    if (millisecond == static_cast<size_t>(-1)) {
      wait();
    } else {
      if (!timedWait(millisecond)) {
        return false;
      }
    }
  }

  if (queue_.empty()) {
    return false;
  }

  element = queue_.front();
  queue_.pop_front();
  assert(size_ > 0);
  --size_;

  return true;
}

template <typename T, typename D>
void ThreadQueue<T, D>::NotifyAll() {
  Lock lock(*this);
  notifyAll();
}

template <typename T, typename D>
void ThreadQueue<T, D>::PushBack(const T& element) {
  Lock lock(*this);

  notify();

  queue_.push_back(element);
  ++size_;
}

template <typename T, typename D>
void ThreadQueue<T, D>::PushBack(const QueueType& queue) {
  Lock lock(*this);

  for (const auto& element : queue) {
    queue_.push_back(element);
    ++size_;
    notify();
  }
}

template <typename T, typename D>
void ThreadQueue<T, D>::PushFront(const T& element) {
  Lock lock(*this);

  notify();

  queue_.push_front(element);
  ++size_;
}

template <typename T, typename D>
void ThreadQueue<T, D>::PushFront(const QueueType& queue) {
  Lock lock(*this);

  for (const auto& element : queue) {
    queue_.push_front(element);
    ++size_;
    notify();
  }
}

template <typename T, typename D>
bool ThreadQueue<T, D>::Swap(QueueType& queue, size_t millisecond) {
  Lock lock(*this);

  if (queue_.empty()) {
    if (millisecond == 0) {
      return false;
    }
    if (millisecond == static_cast<size_t>(-1)) {
      wait();
    } else {
      if (!timedWait(millisecond)) {
        return false;
      }
    }
  }

  if (queue_.empty()) {
    return false;
  }

  queue.swap(queue_);
  size_ = queue.size();

  return true;
}

template <typename T, typename D>
size_t ThreadQueue<T, D>::Size() const {
  Lock lock(*this);
  return size_;
}

template <typename T, typename D>
void ThreadQueue<T, D>::Clear() {
  Lock lock(*this);
  queue_.clear();
  size_ = 0;
}

template <typename T, typename D>
bool ThreadQueue<T, D>::Empty() const {
  Lock lock(*this);
  return queue_.empty();
}

// Compatibility aliases for legacy code
template <typename T, typename D = std::deque<T>>
using Q_ThreadQueue = ThreadQueue<T, D>;

} // namespace tinylib
#endif
