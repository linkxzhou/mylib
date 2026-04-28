#ifndef TINYLIB_SINGLETON_H
#define TINYLIB_SINGLETON_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件实现了线程安全的单例模式，支持多种创建策略和生命周期管理。
// 基于Loki库的设计，提供灵活的单例实现方式。
//
// 主要功能：
// 1. 线程安全的单例模式实现
// 2. 支持多种创建策略（堆创建、静态创建）
// 3. 支持多种生命周期策略（默认、凤凰、不销毁）
// 4. 双重检查锁定模式（DCLP）
// 5. 自动销毁管理
// 6. 支持单例重生（凤凰模式）
//
// 使用注意事项：
// 1. 使用方式：class A : public Singleton<A, CreateStatic, DefaultLifetime>
// 2. CreateUsingNew使用new创建，适合大对象
// 3. CreateStatic使用静态内存，适合小对象
// 4. DefaultLifetime在程序退出时销毁
// 5. PhoenixLifetime允许单例重生
// 6. NoDestroyLifetime不销毁单例
// 7. 线程安全，使用双重检查锁定
//
// 使用示例：
// class MyClass : public Singleton<MyClass, CreateStatic, DefaultLifetime> {
// public:
//   MyClass() { std::cout << "MyClass created" << std::endl; }
//   ~MyClass() { std::cout << "MyClass destroyed" << std::endl; }
//   void Test() { std::cout << "Test MyClass" << std::endl; }
// };
// // 使用：MyClass::getInstance()->Test();

#include "tinylib_monitor.h"
#include <cassert>
#include <cstdlib>
#include <stdexcept>

namespace tinylib {

/**
 * @brief 使用new创建单例的策略
 * @tparam T 单例类型
 * 
 * 在堆上创建对象，适合大对象或需要动态分配的场景。
 */
template <typename T> 
class CreateUsingNew {
public:
  /**
   * @brief 创建对象
   * @return 对象指针
   */
  static T* Create() { return new T; }

  /**
   * @brief 销毁对象
   * @param obj 对象指针
   */
  static void Destroy(T* obj) { delete obj; }
};

/**
 * @brief 使用静态内存创建单例的策略
 * @tparam T 单例类型
 * 
 * 在静态内存上创建对象，适合小对象。
 * 使用placement new在预分配的内存上构造对象。
 */
template <typename T> 
class CreateStatic {
public:
  /**
   * @brief 内存对齐联合体
   */
  union MaxAlign {
    char buffer[sizeof(T)];      // 对象存储空间
    long double long_double;     // 用于对齐
  };

  /**
   * @brief 创建对象
   * @return 对象指针
   */
  static T* Create() {
    static MaxAlign storage;
    return new (&storage) T;
  }

  /**
   * @brief 销毁对象
   * @param obj 对象指针
   */
  static void Destroy(T* obj) { obj->~T(); }
};

/**
 * @brief 默认生命周期策略
 * @tparam T 单例类型
 * 
 * 单例在程序退出时销毁，销毁后再次访问会抛出异常。
 */
template <typename T> 
class DefaultLifetime {
public:
  /**
   * @brief 处理死亡引用（单例已销毁后再次访问）
   * @throw std::logic_error 抛出异常
   */
  static void DeadReference() {
    throw std::logic_error("singleton object has been destroyed.");
  }

  /**
   * @brief 调度销毁操作
   * @param obj 对象指针（未使用）
   * @param destroy_func 销毁函数
   */
  static void ScheduleDestruction(T*, void (*destroy_func)()) { 
    std::atexit(destroy_func); 
  }
};

/**
 * @brief 凤凰生命周期策略
 * @tparam T 单例类型
 * 
 * 允许单例在销毁后重新创建（凤凰涅槃）。
 * 适用于需要在程序退出阶段重新使用单例的场景。
 */
template <typename T> 
class PhoenixLifetime {
public:
  /**
   * @brief 处理死亡引用（允许重生）
   */
  static void DeadReference() { 
    destroyed_once_ = true; 
  }

  /**
   * @brief 调度销毁操作
   * @param obj 对象指针（未使用）
   * @param destroy_func 销毁函数
   */
  static void ScheduleDestruction(T*, void (*destroy_func)()) {
    if (!destroyed_once_) {
      std::atexit(destroy_func);
    }
  }

private:
  static bool destroyed_once_;  // 是否已销毁过一次
};

template <class T> 
bool PhoenixLifetime<T>::destroyed_once_ = false;

/**
 * @brief 不销毁生命周期策略
 * @tparam T 单例类型
 * 
 * 单例不会被销毁，直到程序结束。
 * 适用于需要在整个程序生命周期内存在的单例。
 */
template <typename T> 
struct NoDestroyLifetime {
  /**
   * @brief 调度销毁操作（空实现）
   */
  static void ScheduleDestruction(T*, void (*)()) {}

  /**
   * @brief 处理死亡引用（空实现）
   */
  static void DeadReference() {}
};

/**
 * @brief 线程安全的单例模式实现
 * @tparam T 单例类型
 * @tparam CreatePolicy 创建策略，默认CreateUsingNew
 * @tparam LifetimePolicy 生命周期策略，默认DefaultLifetime
 * 
 * 使用双重检查锁定模式实现线程安全的单例。
 * 支持多种创建策略和生命周期管理策略。
 */
template <typename T, 
          template <class> class CreatePolicy = CreateUsingNew,
          template <class> class LifetimePolicy = DefaultLifetime>
class Singleton {
public:
  using InstanceType = T;           // 实例类型
  using VolatileType = volatile T;  // volatile类型

  /**
   * @brief 获取单例实例
   * @return 单例指针
   * @note 线程安全，使用双重检查锁定
   */
  static T* GetInstance() {
    if (!instance_) {
      ThreadLock::Lock lock(thread_lock_);
      if (!instance_) {
        if (destroyed_) {
          LifetimePolicy<T>::DeadReference();
          destroyed_ = false;
        }
        instance_ = CreatePolicy<T>::Create();
        LifetimePolicy<T>::ScheduleDestruction(
            const_cast<T*>(static_cast<const volatile T*>(instance_)),
            &DestroySingleton);
      }
    }

    return const_cast<T*>(static_cast<const volatile T*>(instance_));
  }

  /**
   * @brief 虚析构函数
   */
  virtual ~Singleton() {}

private:
  /**
   * @brief 销毁单例
   * @note 由atexit调用
   */
  static void DestroySingleton() {
    assert(!destroyed_);
    CreatePolicy<T>::Destroy(const_cast<T*>(static_cast<const volatile T*>(instance_)));
    instance_ = nullptr;
    destroyed_ = true;
  }

  /**
   * @brief 默认构造函数（保护）
   */
protected:
  Singleton() {}

private:

  // 禁止拷贝构造和赋值操作
  Singleton(const Singleton&) = delete;
  Singleton& operator=(const Singleton&) = delete;

private:
  static ThreadLock thread_lock_;      // 线程锁
  static volatile T* instance_;        // 单例指针
  static bool destroyed_;              // 是否已销毁
};

// 静态成员初始化
template <class T, template <class> class CreatePolicy,
          template <class> class LifetimePolicy>
ThreadLock Singleton<T, CreatePolicy, LifetimePolicy>::thread_lock_;

template <class T, template <class> class CreatePolicy,
          template <class> class LifetimePolicy>
bool Singleton<T, CreatePolicy, LifetimePolicy>::destroyed_ = false;

template <class T, template <class> class CreatePolicy,
          template <class> class LifetimePolicy>
volatile T* Singleton<T, CreatePolicy, LifetimePolicy>::instance_ = nullptr;

// Compatibility aliases for legacy code
template <typename T,
          template <class> class CreatePolicy  = CreateUsingNew,
          template <class> class LifetimePolicy = DefaultLifetime>
using Q_Singleton = Singleton<T, CreatePolicy, LifetimePolicy>;

}  // namespace tinylib

#endif  // TINYLIB_SINGLETON_H
