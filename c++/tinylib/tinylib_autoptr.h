#ifndef TINYLIB_AUTO_PTR_H
#define TINYLIB_AUTO_PTR_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件实现了引用计数智能指针AutoPtr，用于自动管理堆内存对象的生命周期。
// 通过引用计数机制，当最后一个指针销毁时自动释放对象。
//
// 主要功能：
// 1. 引用计数管理，自动释放内存
// 2. 支持原子操作的引用计数（线程安全）
// 3. 支持非原子操作的引用计数（单线程）
// 4. 支持类型转换（dynamic_cast）
// 5. 支持指针语义（->、*运算符）
// 6. 支持比较操作
//
// 使用注意事项：
// 1. 被管理的对象必须继承自HandleBase或HandleBaseT
// 2. 默认使用原子操作，线程安全
// 3. 可以使用HandleBaseT<int>实现非原子版本（性能更高）
// 4. 空指针解引用会抛出AutoPtrNullException异常
// 5. 支持不同类型智能指针之间的赋值（需要类型兼容）
// 6. 可以通过setNoDelete()禁止自动删除
// 7. 使用swap()方法可以高效交换两个智能指针

#include "atomic.h"
#include "tinylib_exception.h"
#include <utility>
#include <string>

namespace tinylib {

/**
 * @brief 智能指针空指针异常
 */
struct AutoPtrNullException : public Exception {
  explicit AutoPtrNullException(const std::string& message) 
      : Exception(message) {}
  ~AutoPtrNullException() noexcept {}
};

/**
 * @brief 引用计数基类模板
 * @tparam T 原子类型，可以是Atomic或int
 * 
 * 提供引用计数的基础功能，支持原子和非原子两种模式。
 * 被管理的对象必须继承此类。
 */
template <class T> 
class HandleBaseT {
public:
  using atomic_type = T;  // 原子类型定义

  /**
   * @brief 拷贝赋值运算符（不拷贝引用计数）
   */
  HandleBaseT& operator=(const HandleBaseT&) { return *this; }

  /**
   * @brief 增加引用计数
   */
  void IncRef() { atomic_.increment_fast(); }

  /**
   * @brief 减少引用计数，当计数为0时删除对象
   */
  void DecRef() {
    if (atomic_.decrement_and_test_zero() && !no_delete_) {
      no_delete_ = true;
      delete this;
    }
  }

  /**
   * @brief 获取当前引用计数
   * @return 引用计数值
   */
  int GetRef() const { return atomic_.load(); }

  /**
   * @brief 设置是否禁止自动删除
   * @param no_delete true表示禁止自动删除
   */
  void SetNoDelete(bool no_delete) { no_delete_ = no_delete; }

protected:
  /**
   * @brief 默认构造函数，初始化引用计数为0
   */
  HandleBaseT() : atomic_(0), no_delete_(false) {}

  /**
   * @brief 拷贝构造函数，不拷贝引用计数
   */
  HandleBaseT(const HandleBaseT&) : atomic_(0), no_delete_(false) {}

  /**
   * @brief 虚析构函数
   */
  virtual ~HandleBaseT() {}

protected:
  atomic_type atomic_;  // 引用计数器
  bool no_delete_;      // 是否禁止自动删除
};

// 非原子版本的特化实现（单线程使用）
template <> 
inline void HandleBaseT<int>::IncRef() { 
  ++atomic_; 
}

template <> 
inline void HandleBaseT<int>::DecRef() {
  if (--atomic_ == 0 && !no_delete_) {
    no_delete_ = true;
    delete this;
  }
}

template <> 
inline int HandleBaseT<int>::GetRef() const { 
  return atomic_; 
}

// 类型别名：默认使用原子版本（线程安全）
using HandleBase = HandleBaseT<Atomic>;

/**
 * @brief 引用计数智能指针
 * @tparam T 被管理的对象类型，必须继承自HandleBase
 * 
 * 实现引用计数智能指针，自动管理对象生命周期。
 * 支持拷贝、赋值、类型转换等操作。
 */
template <typename T> 
class AutoPtr {
public:
  using element_type = T;  // 元素类型定义

  /**
   * @brief 构造函数
   * @param ptr 原始指针，默认为nullptr
   */
  explicit AutoPtr(T* ptr = nullptr) : ptr_(ptr) {
    if (ptr_) {
      ptr_->IncRef();
    }
  }

  /**
   * @brief 模板拷贝构造函数，支持不同类型的转换
   * @tparam Y 源对象类型
   * @param other 源智能指针
   */
  template <typename Y> 
  AutoPtr(const AutoPtr<Y>& other) : ptr_(other.ptr_) {
    if (ptr_) {
      ptr_->IncRef();
    }
  }

  /**
   * @brief 拷贝构造函数
   * @param other 源智能指针
   */
  AutoPtr(const AutoPtr& other) : ptr_(other.ptr_) {
    if (ptr_) {
      ptr_->IncRef();
    }
  }

  /**
   * @brief 析构函数，自动减少引用计数
   */
  ~AutoPtr() {
    if (ptr_) {
      ptr_->DecRef();
    }
  }

  /**
   * @brief 原始指针赋值运算符
   * @param ptr 原始指针
   * @return 当前对象引用
   */
  AutoPtr& operator=(T* ptr) {
    if (ptr_ != ptr) {
      if (ptr) {
        ptr->IncRef();
      }

      T* old_ptr = ptr_;
      ptr_ = ptr;

      if (old_ptr) {
        old_ptr->DecRef();
      }
    }
    return *this;
  }

  /**
   * @brief 模板赋值运算符，支持不同类型的转换
   * @tparam Y 源对象类型
   * @param other 源智能指针
   * @return 当前对象引用
   */
  template <typename Y> 
  AutoPtr& operator=(const AutoPtr<Y>& other) {
    if (ptr_ != other.ptr_) {
      if (other.ptr_) {
        other.ptr_->IncRef();
      }

      T* old_ptr = ptr_;
      ptr_ = other.ptr_;

      if (old_ptr) {
        old_ptr->DecRef();
      }
    }
    return *this;
  }

  /**
   * @brief 拷贝赋值运算符
   * @param other 源智能指针
   * @return 当前对象引用
   */
  AutoPtr& operator=(const AutoPtr& other) {
    if (ptr_ != other.ptr_) {
      if (other.ptr_) {
        other.ptr_->IncRef();
      }

      T* old_ptr = ptr_;
      ptr_ = other.ptr_;

      if (old_ptr) {
        old_ptr->DecRef();
      }
    }
    return *this;
  }

  /**
   * @brief 动态类型转换（从智能指针）
   * @tparam Y 源对象类型
   * @param other 源智能指针
   * @return 转换后的智能指针
   */
  template <class Y> 
  static AutoPtr DynamicCast(const AutoPtr<Y>& other) {
    return AutoPtr(dynamic_cast<T*>(other.ptr_));
  }

  /**
   * @brief 动态类型转换（从原始指针）
   * @tparam Y 源对象类型
   * @param ptr 原始指针
   * @return 转换后的智能指针
   */
  template <class Y> 
  static AutoPtr DynamicCast(Y* ptr) {
    return AutoPtr(dynamic_cast<T*>(ptr));
  }

  /**
   * @brief 获取原始指针
   * @return 原始指针
   */
  T* Get() const { return ptr_; }

  /**
   * @brief 成员访问运算符
   * @return 原始指针
   * @throw AutoPtrNullException 如果指针为空
   */
  T* operator->() const {
    if (!ptr_) {
      ThrowNullHandleException();
    }
    return ptr_;
  }

  /**
   * @brief 解引用运算符
   * @return 对象引用
   * @throw AutoPtrNullException 如果指针为空
   */
  T& operator*() const {
    if (!ptr_) {
      ThrowNullHandleException();
    }
    return *ptr_;
  }

  /**
   * @brief 布尔转换运算符
   * @return true表示指针非空，false表示指针为空
   */
  explicit operator bool() const { return ptr_ != nullptr; }

  /**
   * @brief 交换两个智能指针
   * @param other 另一个智能指针
   */
  void Swap(AutoPtr& other) { std::swap(ptr_, other.ptr_); }

private:
  /**
   * @brief 抛出空指针异常
   * @throw AutoPtrNullException
   */
  void ThrowNullHandleException() const;

  template <typename U> friend class AutoPtr;  // 允许不同类型的AutoPtr访问私有成员

private:
  T* ptr_;  // 原始指针
};

template <typename T>
inline void AutoPtr<T>::ThrowNullHandleException() const {
  throw AutoPtrNullException("autoptr null handle error");
}

/**
 * @brief 相等比较运算符
 */
template <typename T, typename U>
inline bool operator==(const AutoPtr<T>& lhs, const AutoPtr<U>& rhs) {
  T* l = lhs.Get();
  U* r = rhs.Get();
  if (l && r) {
    return *l == *r;
  } else {
    return !l && !r;
  }
}

/**
 * @brief 不相等比较运算符
 */
template <typename T, typename U>
inline bool operator!=(const AutoPtr<T>& lhs, const AutoPtr<U>& rhs) {
  T* l = lhs.Get();
  U* r = rhs.Get();
  if (l && r) {
    return *l != *r;
  } else {
    return l || r;
  }
}

/**
 * @brief 小于比较运算符
 */
template <typename T, typename U>
inline bool operator<(const AutoPtr<T>& lhs, const AutoPtr<U>& rhs) {
  T* l = lhs.Get();
  U* r = rhs.Get();
  if (l && r) {
    return *l < *r;
  } else {
    return !l && r;
  }
}

// Compatibility aliases for legacy code
template <typename T> using Q_HandleBaseT = HandleBaseT<T>;
using Q_HandleBase = HandleBase;
template <typename T> using Q_AutoPtr = AutoPtr<T>;

} // namespace tinylib
#endif
