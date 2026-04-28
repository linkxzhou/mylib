# TinyLib C++11 重构计划

## 项目概述

TinyLib 是一个C++工具库，包含线程、同步、智能指针、网络、配置解析等功能模块。当前代码使用pthread、自定义智能指针和原子操作实现，需要全面重构为C++11标准。

## 项目结构分析

### 核心模块

#### 1. 线程和同步模块（需重点重构）
- `atomic.h` / `atomic_asm.h` - 自定义原子操作 → 使用 `std::atomic`
- `tc_thread.h` - pthread封装 → 使用 `std::thread`
- `tc_lock.h` - RAII锁封装 → 使用 `std::lock_guard` / `std::unique_lock`
- `tc_thread_mutex.h` - pthread_mutex封装 → 使用 `std::mutex` / `std::recursive_mutex`
- `tc_thread_cond.h` - pthread条件变量 → 使用 `std::condition_variable`
- `tc_monitor.h` - 监视器模式 → 重构为C++11条件变量
- `tc_thread_rwlock.h` - 读写锁 → 使用 `std::shared_mutex` (C++17) 或保留pthread
- `tc_sem_mutex.h` - 信号量 → 使用 `std::counting_semaphore` (C++20) 或保留
- `tc_thread_pool.h` / `tc_thread_pool.cpp` - 线程池 → 全面重构

#### 2. 智能指针模块（需完全重构）
- `tc_autoptr.h` - 引用计数智能指针 → 使用 `std::shared_ptr` / `std::unique_ptr`

#### 3. 容器和数据结构模块（部分保留）
- `tc_thread_queue.h` - 线程安全队列 → 使用std::mutex保护
- `tc_squeue.h` - 安全队列
- `tc_timeout_queue.h` - 超时队列
- `tc_hashmap.h` / `tc_multi_hashmap.h` - 自定义HashMap → 考虑使用 `std::unordered_map`
- `tc_rbtree.h` - 红黑树 → 考虑使用 `std::map` / `std::set`
- `tc_bitmap.h` - 位图 → 可使用 `std::bitset` 或保留

#### 4. 工具类模块（需改进）
- `tc_common.h` / `tc_common.cpp` - 通用工具函数
- `tc_singleton.h` - 单例模式 → 使用C++11线程安全静态局部变量
- `tc_functor.h` - 函数对象 → 使用 `std::function` / lambda
- `tc_config.h` - 配置解析
- `tc_option.h` - 命令行参数解析

#### 5. 网络和IO模块（保留，小改进）
- `tc_socket.h` / `tc_socket.cpp` - Socket封装
- `tc_clientsocket.h` / `tc_clientsocket.cpp` - 客户端Socket
- `tc_epoller.h` / `tc_epoller.cpp` - epoll封装
- `tc_epoll_server.h` / `tc_epoll_server.cpp` - epoll服务器
- `tc_http.h` / `tc_http.cpp` - HTTP协议
- `tc_http_async.h` / `tc_http_async.cpp` - 异步HTTP
- `tc_cgi.h` / `tc_cgi.cpp` - CGI解析

#### 6. 其他模块（保留）
- `tc_file.h` / `tc_file.cpp` - 文件操作
- `tc_logger.h` / `tc_logger.cpp` - 日志系统
- `tc_md5.h` / `tc_md5.cpp` - MD5算法
- `tc_des.h` / `tc_des.cpp` - DES加密
- `tc_base64.h` - Base64编码
- `tc_shm.h` / `tc_shm.cpp` - 共享内存
- `tc_mem_chunk.h` / `tc_mem_chunk.cpp` - 内存块管理
- `tc_mem_queue.h` / `tc_mem_queue.cpp` - 内存队列

## 编码问题

### 当前状态
- 大部分文件已经是UTF-8编码
- `tc_thread_pool.h` 等文件存在中文注释乱码（可能是GBK编码）

### 解决方案
1. 检测所有文件编码
2. 将非UTF-8文件转换为UTF-8
3. 重新编写或修复乱码的中文注释

## C++11重构详细计划

### 阶段1: 基础设施重构（优先级最高）

#### 1.1 原子操作重构
**文件**: `atomic.h`, `atomic_asm.h`

**当前实现**:
```cpp
class Atomic {
    atomic_t value_;  // 使用汇编实现
    void increment_fast();
    bool decrement_and_test_zero();
};
```

**重构为**:
```cpp
using Atomic = std::atomic<int>;
using AtomicInt = std::atomic<int>;
using AtomicCounter = std::atomic<int>;
```

**策略**:
- 直接使用 `std::atomic<int>`
- 保留类型别名以兼容现有代码
- 删除 `atomic_asm.h` 汇编代码
- 更新所有使用原子操作的代码

#### 1.2 智能指针重构
**文件**: `tc_autoptr.h`

**当前实现**:
```cpp
template <typename T>
class AutoPtr {
    T* ptr_;
    // 引用计数管理
};

class HandleBase {
    Atomic atomic_;  // 引用计数
    void IncRef();
    void DecRef();
};
```

**重构为**:
```cpp
// 使用标准库智能指针
template<typename T>
using AutoPtr = std::shared_ptr<T>;

// 不再需要HandleBase基类
// 对象不需要继承特定基类
```

**策略**:
- 使用 `std::shared_ptr` 替换 `AutoPtr`
- 使用 `std::unique_ptr` 替换独占所有权场景
- 使用 `std::weak_ptr` 处理循环引用
- 删除 `HandleBase` / `HandleBaseT` 基类要求
- 更新所有继承 `HandleBase` 的类

#### 1.3 互斥锁重构
**文件**: `tc_thread_mutex.h`

**当前实现**:
```cpp
class ThreadMutex {
    pthread_mutex_t mutex_;
    void lock() const;
    void unlock() const;
    bool tryLock() const;
};

class ThreadRecMutex {
    pthread_mutex_t mutex_;
    mutable int count_;
};
```

**重构为**:
```cpp
// 直接使用标准库
using ThreadMutex = std::mutex;
using ThreadRecMutex = std::recursive_mutex;
```

**策略**:
- 使用 `std::mutex` 替换 `ThreadMutex`
- 使用 `std::recursive_mutex` 替换 `ThreadRecMutex`
- 简化接口，去掉const修饰（标准库不需要）

#### 1.4 锁封装重构
**文件**: `tc_lock.h`

**当前实现**:
```cpp
template <typename T>
class LockT {
    const T& mutex_;
    mutable bool acquired_;
};

template <typename T>
class TryLockT : public LockT<T> {};
```

**重构为**:
```cpp
// 直接使用标准库RAII锁
template<typename T>
using LockT = std::lock_guard<T>;

template<typename T>
using UniqueLockT = std::unique_lock<T>;

// TryLock需要自定义实现
template<typename T>
class TryLockT {
    std::unique_lock<T> lock_;
public:
    explicit TryLockT(T& mutex) : lock_(mutex, std::try_to_lock) {}
    bool Acquired() const { return lock_.owns_lock(); }
};
```

**策略**:
- 使用 `std::lock_guard` 替换简单锁场景
- 使用 `std::unique_lock` 替换需要手动控制的锁场景
- 保留 `TryLockT` 作为 `std::unique_lock` 的便利包装

#### 1.5 条件变量重构
**文件**: `tc_thread_cond.h`

**当前实现**:
```cpp
class ThreadCond {
    pthread_cond_t cond_;
    void signal();
    void broadcast();
    void wait(const ThreadMutex& mutex);
    bool timedWait(const ThreadMutex& mutex, int millisecond);
};
```

**重构为**:
```cpp
using ThreadCond = std::condition_variable;

// 封装超时等待
class ThreadCond {
    std::condition_variable cv_;
public:
    void signal() { cv_.notify_one(); }
    void broadcast() { cv_.notify_all(); }

    template<typename Mutex>
    void wait(std::unique_lock<Mutex>& lock) {
        cv_.wait(lock);
    }

    template<typename Mutex>
    bool timedWait(std::unique_lock<Mutex>& lock, int millisecond) {
        return cv_.wait_for(lock, std::chrono::milliseconds(millisecond))
               == std::cv_status::no_timeout;
    }
};
```

#### 1.6 监视器模式重构
**文件**: `tc_monitor.h`

**当前实现**:
```cpp
template <class T, class P>
class Monitor {
    T mutex_;
    mutable P cond_;
    mutable int notify_count_;

    void wait() const;
    void notify();
    void notifyAll();
};

using ThreadLock = Monitor<ThreadMutex, ThreadCond>;
```

**重构为**:
```cpp
template <typename Mutex = std::mutex>
class Monitor {
    mutable Mutex mutex_;
    mutable std::condition_variable_any cond_;
    mutable int notify_count_;

public:
    using Lock = std::unique_lock<Monitor>;

    void lock() {
        mutex_.lock();
        notify_count_ = 0;
    }

    void unlock() {
        NotifyImpl(notify_count_);
        mutex_.unlock();
    }

    void wait() const {
        std::unique_lock<Mutex> lock(mutex_, std::adopt_lock);
        cond_.wait(lock);
        lock.release();
    }

    template<typename Rep, typename Period>
    bool timedWait(const std::chrono::duration<Rep, Period>& timeout) const {
        std::unique_lock<Mutex> lock(mutex_, std::adopt_lock);
        auto result = cond_.wait_for(lock, timeout);
        lock.release();
        return result == std::cv_status::no_timeout;
    }

    void notify() {
        if (notify_count_ != -1) ++notify_count_;
    }

    void notifyAll() {
        notify_count_ = -1;
    }

private:
    void NotifyImpl(int count) const {
        if (count == -1) {
            cond_.notify_all();
        } else {
            while (count-- > 0) {
                cond_.notify_one();
            }
        }
    }
};

using ThreadLock = Monitor<std::mutex>;
using ThreadRecLock = Monitor<std::recursive_mutex>;
```

#### 1.7 线程类重构
**文件**: `tc_thread.h`

**当前实现**:
```cpp
class Thread : public Runnable {
    pthread_t tid_;
    bool running_;
    ThreadLock lock_;

    ThreadControl Start();
    virtual void run() = 0;
};

class ThreadControl {
    pthread_t thread_;
    void Join();
    void Detach();
    static void Sleep(long millisecond);
};
```

**重构为**:
```cpp
class Thread {
    std::thread thread_;
    std::atomic<bool> running_{false};

public:
    Thread() = default;
    virtual ~Thread() {
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    void Start() {
        if (running_) {
            throw ThreadException("Thread already started");
        }
        thread_ = std::thread(&Thread::run, this);
        running_ = true;
    }

    void Join() {
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    void Detach() {
        if (thread_.joinable()) {
            thread_.detach();
        }
    }

    bool IsAlive() const {
        return running_.load();
    }

    std::thread::id GetId() const {
        return thread_.get_id();
    }

    static void Sleep(int milliseconds) {
        std::this_thread::sleep_for(std::chrono::milliseconds(milliseconds));
    }

    static void Yield() {
        std::this_thread::yield();
    }

protected:
    virtual void run() = 0;
};
```

**策略**:
- 使用 `std::thread` 替换pthread
- 使用 `std::this_thread` 命名空间下的函数
- 使用 `std::thread::id` 替换 `pthread_t`
- 删除 `ThreadControl` 类，功能合并到 `Thread`
- 使用 `std::atomic<bool>` 替换手动加锁的running标志

### 阶段2: 高级组件重构

#### 2.1 线程池重构
**文件**: `tc_thread_pool.h`, `tc_thread_pool.cpp`

**问题**:
- 当前有严重的中文注释乱码
- 使用复杂的 `FunctorWrapper` 系统

**重构为**:
```cpp
class ThreadPool {
    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> tasks_;

    std::mutex queue_mutex_;
    std::condition_variable condition_;
    std::atomic<bool> stop_{false};

public:
    explicit ThreadPool(size_t num_threads);
    ~ThreadPool();

    template<typename F, typename... Args>
    auto Enqueue(F&& f, Args&&... args)
        -> std::future<typename std::result_of<F(Args...)>::type>;

    void Stop();
    void WaitForAllDone();
    size_t GetThreadNum() const;
    size_t GetJobNum() const;
};
```

**策略**:
- 使用 `std::function<void()>` 替换 `FunctorWrapper`
- 使用 `std::future` / `std::promise` 实现任务返回值
- 使用 `std::queue` 存储任务
- 删除复杂的 `ThreadData` 机制，使用 `thread_local`
- 简化接口和实现

#### 2.2 函数对象重构
**文件**: `tc_functor.h`

**当前实现**:
- 复杂的函数对象封装系统

**重构为**:
```cpp
// 直接使用标准库
template<typename Signature>
using Functor = std::function<Signature>;

// 如果需要保留接口兼容性
template<typename F>
auto MakeFunctor(F&& f) {
    return std::function(std::forward<F>(f));
}
```

**策略**:
- 使用 `std::function` 替换自定义函数对象
- 使用 lambda 表达式替换函数对象创建
- 使用 `std::bind` 或 lambda 捕获实现参数绑定

#### 2.3 单例模式重构
**文件**: `tc_singleton.h`

**当前实现**:
```cpp
template<typename T>
class Singleton {
    static T* instance_;
    static ThreadMutex mutex_;
public:
    static T* GetInstance() {
        if (!instance_) {
            Lock sync(mutex_);
            if (!instance_) {
                instance_ = new T();
            }
        }
        return instance_;
    }
};
```

**重构为**:
```cpp
template<typename T>
class Singleton {
public:
    static T& GetInstance() {
        static T instance;  // C++11保证线程安全初始化
        return instance;
    }

    Singleton(const Singleton&) = delete;
    Singleton& operator=(const Singleton&) = delete;

protected:
    Singleton() = default;
    ~Singleton() = default;
};
```

**策略**:
- 使用C++11的线程安全静态局部变量（Magic Statics）
- 删除显式锁和双重检查
- 简化代码，提高性能

### 阶段3: 容器和工具类优化

#### 3.1 HashMap重构
**文件**: `tc_hashmap.h`, `tc_multi_hashmap.h`

**建议**:
- 评估是否可以直接使用 `std::unordered_map` / `std::unordered_multimap`
- 如果有特殊需求（如共享内存），保留但使用C++11特性改进

#### 3.2 红黑树评估
**文件**: `tc_rbtree.h`

**建议**:
- 评估是否可以使用 `std::map` / `std::set`
- 如果需要自定义实现，使用智能指针管理节点

#### 3.3 线程安全队列重构
**文件**: `tc_thread_queue.h`, `tc_squeue.h`

**重构策略**:
- 使用 `std::mutex` 和 `std::condition_variable` 保护
- 使用 `std::queue` 或 `std::deque` 作为底层容器

### 阶段4: Google C++编程规范应用

#### 4.1 命名规范
**当前问题**:
- 混合使用大小写命名
- 类名有的是驼峰，有的是下划线

**Google规范**:
- 类名: `PascalCase` (如 `ThreadPool`, `HttpServer`)
- 函数名: `PascalCase` (如 `GetInstance`, `StartServer`)
- 变量名: `snake_case` (如 `thread_pool_`, `is_running_`)
- 常量: `kConstantName` (如 `kMaxThreads`)
- 私有成员变量: 后缀 `_` (如 `mutex_`, `count_`)
- 命名空间: 小写 (如 `tinylib`, `internal`)

#### 4.2 文件命名
**当前**:
- `tc_*.h` - q前缀含义不明
- `tc_*.h` - tc前缀含义不明

**建议**:
- 使用描述性文件名，如 `thread_pool.h`, `http_client.h`
- 或保留前缀但添加说明注释

#### 4.3 头文件保护
**当前**: 使用 `#ifndef` / `#define`
**Google规范**: 继续使用或改用 `#pragma once` (更简洁，广泛支持)

#### 4.4 注释规范
**当前**: 混合使用中英文，有乱码
**Google规范**:
- 文件头注释: 版权、文件说明
- 类注释: 说明类的用途和使用方法
- 函数注释: 使用Doxygen风格
- 避免无意义注释

**示例**:
```cpp
// Copyright (c) 2025 TinyLib Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// ...

/// @brief Thread-safe queue implementation.
///
/// This class provides a thread-safe queue using std::mutex and
/// std::condition_variable. It supports blocking and non-blocking operations.
///
/// Example usage:
/// @code
///   ThreadSafeQueue<int> queue;
///   queue.Push(42);
///   int value = queue.Pop();
/// @endcode
template<typename T>
class ThreadSafeQueue {
  ...
};
```

#### 4.5 代码格式
**Google规范**:
- 缩进: 2空格
- 行宽: 80字符（可适当放宽到100）
- 左花括号不换行
- 指针和引用: `int* ptr` 或 `int *ptr` (统一即可)

#### 4.6 使用C++11特性
- 使用 `nullptr` 替换 `NULL`
- 使用 `override` 标记虚函数重写
- 使用 `= default` 和 `= delete`
- 使用 `auto` 简化类型声明（适度）
- 使用范围for循环: `for (auto& item : container)`
- 使用初始化列表: `std::vector<int> v{1, 2, 3};`
- 使用 `constexpr` 定义编译期常量
- 使用 `enum class` 替换 `enum`

## 编码修复计划

### 问题文件
1. `tc_thread_pool.h` - 中文注释乱码

### 修复步骤
1. 检测原始编码（可能是GBK）
2. 转换为UTF-8
3. 重新编写或修复注释
4. 验证所有文件编码一致性

## 实施步骤

### 第1周: 基础设施重构
1. ✅ Day 1-2: 重构 `atomic.h`
2. ✅ Day 2-3: 重构 `tc_thread_mutex.h`
3. ✅ Day 3-4: 重构 `tc_lock.h`
4. ✅ Day 4-5: 重构 `tc_thread_cond.h` 和 `tc_monitor.h`
5. ✅ Day 5-7: 重构 `tc_thread.h`

### 第2周: 智能指针和容器
1. Day 1-3: 重构 `tc_autoptr.h` 和所有使用它的代码
2. Day 4-5: 重构 `tc_singleton.h`
3. Day 6-7: 评估和重构队列类

### 第3周: 高级组件
1. Day 1-3: 重构 `tc_thread_pool.h` 和 `.cpp`
2. Day 4-5: 重构 `tc_functor.h`
3. Day 6-7: 测试所有重构的线程相关功能

### 第4周: 编码规范和优化
1. Day 1-2: 修复所有编码问题，统一UTF-8
2. Day 3-4: 应用Google C++命名规范
3. Day 5-6: 代码审查和格式化
4. Day 7: 最终测试和文档更新

## 兼容性策略

### 方案1: 直接替换（激进）
- 直接使用标准库类型
- 删除所有自定义实现
- 需要修改所有使用代码

### 方案2: 类型别名（温和）
```cpp
// 新代码
namespace tinylib {
    // 使用标准库，但保留原名称
    using Atomic = std::atomic<int>;
    using ThreadMutex = std::mutex;

    template<typename T>
    using AutoPtr = std::shared_ptr<T>;
}
```
- 保持API兼容性
- 逐步迁移
- 推荐方案

### 方案3: 命名空间隔离（保守）
```cpp
namespace tinylib {
    // 保留旧实现
    namespace v1 {
        class Atomic { ... };
    }

    // 新实现
    namespace v2 {
        using Atomic = std::atomic<int>;
    }

    // 默认使用新版本
    using namespace v2;
}
```

## 测试计划

### 单元测试
- 为每个重构的类编写单元测试
- 使用Google Test框架

### 性能测试
- 对比重构前后性能
- 重点测试线程池、原子操作、智能指针

### 兼容性测试
- 确保现有代码可以编译
- 确保功能正确性

## 文档更新

### 需要更新的文档
1. README.md - 更新编译要求（C++11）
2. API文档 - 更新所有接口说明
3. 示例代码 - 使用C++11语法重写
4. 迁移指南 - 帮助用户迁移旧代码

## 风险和注意事项

### 风险
1. **性能变化**: 标准库实现可能与自定义实现性能不同
2. **行为差异**: 标准库行为可能与自定义实现有细微差别
3. **编译器支持**: 需要C++11支持（GCC 4.8+, Clang 3.3+, MSVC 2013+）

### 注意事项
1. **引用计数语义**: `std::shared_ptr` 与 `AutoPtr` 行为可能不同
2. **线程安全**: 确保所有多线程代码正确使用互斥量
3. **内存管理**: 智能指针切换需要仔细处理对象生命周期
4. **异常安全**: 标准库广泛使用异常，确保正确处理

## 编译选项

### Makefile更新
```makefile
CXX = g++
CXXFLAGS = -std=c++11 -Wall -Wextra -O2 -pthread
# 或者
CXXFLAGS = -std=c++14 -Wall -Wextra -O2 -pthread
```

### CMakeLists.txt（建议添加）
```cmake
cmake_minimum_required(VERSION 3.10)
project(tinylib CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_options(-Wall -Wextra -Wpedantic)

# 线程支持
find_package(Threads REQUIRED)

# 库文件
add_library(tinylib STATIC
    tc_common.cpp
    tc_thread_pool.cpp
    # ... 其他源文件
)

target_link_libraries(tinylib PUBLIC Threads::Threads)
```

## 总结

本重构计划将 TinyLib 从基于pthread和自定义实现的C++库，全面升级为使用C++11标准库的现代C++库。重构后代码将更加简洁、可维护、可移植，并符合Google C++编程规范。

预计完整重构需要3-4周时间，建议分阶段实施，确保每个阶段都经过充分测试。
