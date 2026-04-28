#ifndef TINYLIB_ATOMIC_H
#define TINYLIB_ATOMIC_H

// Copyright (c) 2025 tinylib
// 
// 文件功能：
// 本文件提供了基于C++11标准的原子操作封装类Atomic，用于实现线程安全的整数操作。
// 该类封装了底层的汇编级原子操作，提供了类型安全、RAII风格的高级接口。
//
// 主要功能：
// 1. 原子读取和写入操作
// 2. 原子加减操作（fetch_add/fetch_sub/add_fetch/sub_fetch）
// 3. 原子自增自减操作（increment/decrement）
// 4. 测试操作（如减一并测试是否为零）
// 5. 支持C++运算符重载，使用更加自然
//
// 使用注意事项：
// 1. 本类不可复制，但支持移动语义
// 2. 所有操作都是线程安全的，无需额外加锁
// 3. 底层依赖atomic_asm.h中的汇编实现，需要确保平台支持
// 4. 适用于多线程环境下的计数器、引用计数等场景
// 5. 性能敏感场景可使用increment_fast/decrement_fast，这些方法不返回值
// 6. 移动操作不是原子的，仅在构造和赋值时使用
// 7. 类型别名AtomicInt和AtomicCounter可用于提高代码可读性

#include "atomic_asm.h"
#include <cstdint>
#include <type_traits>

namespace tinylib {

/**
 * @brief 原子操作封装类
 * 
 * 提供线程安全的整数原子操作，封装了底层汇编实现，
 * 支持RAII和类型安全，符合现代C++11标准。
 */
class Atomic {
public:
    using value_type = int;  // 值类型定义
    
    // 构造函数
    constexpr Atomic() noexcept : value_{} {}  // 默认构造，初始化为0
    constexpr explicit Atomic(value_type initial_value) noexcept : value_(initial_value) {}  // 带初始值的构造函数
    
    // 禁止拷贝和移动
    Atomic(const Atomic&) = delete;  // 删除拷贝构造函数
    Atomic& operator=(const Atomic&) = delete;  // 删除拷贝赋值运算符
    Atomic(Atomic&&) = delete;  // 删除移动构造函数
    Atomic& operator=(Atomic&&) = delete;  // 删除移动赋值运算符
    
    // 前置自增/自减运算符
    Atomic& operator++() noexcept {  // 前置自增：++a
        increment();
        return *this;
    }
    
    Atomic& operator--() noexcept {  // 前置自减：--a
        decrement();
        return *this;
    }
    
    // 后置自增/自减运算符
    value_type operator++(int) noexcept {  // 后置自增：a++，返回旧值
        return fetch_add(1);
    }
    
    value_type operator--(int) noexcept {  // 后置自减：a--，返回旧值
        return fetch_sub(1);
    }
    
    // 类型转换运算符，支持隐式转换为int
    operator value_type() const noexcept { return load(); }
    
    // 复合赋值运算符
    Atomic& operator+=(value_type n) noexcept {  // 原子加法赋值：a += n
        fetch_add(n);
        return *this;
    }
    
    Atomic& operator-=(value_type n) noexcept {  // 原子减法赋值：a -= n
        fetch_sub(n);
        return *this;
    }
    
    // 赋值运算符，原子地设置新值
    Atomic& operator=(value_type n) noexcept {
        store(n);
        return *this;
    }
    
    /**
     * @brief 原子读取当前值
     * @return 当前存储的值
     */
    value_type load() const noexcept {
        return atomic_read(&value_);
    }
    
    /**
     * @brief 原子写入新值
     * @param desired 要设置的新值
     */
    void store(value_type desired) noexcept {
        atomic_set(&value_, desired);
    }
    
    /**
     * @brief 原子加法，返回旧值
     * @param arg 要加的值
     * @return 加法操作前的旧值
     */
    value_type fetch_add(value_type arg) noexcept {
        return atomic_add_return(arg, &value_) - arg;
    }
    
    /**
     * @brief 原子减法，返回旧值
     * @param arg 要减的值
     * @return 减法操作前的旧值
     */
    value_type fetch_sub(value_type arg) noexcept {
        return atomic_sub_return(arg, &value_) + arg;
    }
    
    /**
     * @brief 原子加法，返回新值
     * @param arg 要加的值
     * @return 加法操作后的新值
     */
    value_type add_fetch(value_type arg) noexcept {
        return atomic_add_return(arg, &value_);
    }
    
    /**
     * @brief 原子减法，返回新值
     * @param arg 要减的值
     * @return 减法操作后的新值
     */
    value_type sub_fetch(value_type arg) noexcept {
        return atomic_sub_return(arg, &value_);
    }
    
    /**
     * @brief 原子自增1，返回新值
     * @return 自增后的新值
     */
    value_type increment() noexcept {
        return add_fetch(1);
    }
    
    /**
     * @brief 原子自减1，返回新值
     * @return 自减后的新值
     */
    value_type decrement() noexcept {
        return sub_fetch(1);
    }
    
    /**
     * @brief 快速自增1，不返回值
     * @note 性能优于increment()，适用于不需要返回值的场景
     */
    void increment_fast() noexcept {
        atomic_inc(&value_);
    }
    
    /**
     * @brief 快速自减1，不返回值
     * @note 性能优于decrement()，适用于不需要返回值的场景
     */
    void decrement_fast() noexcept {
        atomic_dec(&value_);
    }
    
    /**
     * @brief 原子自减1并测试结果是否为0
     * @return true表示结果为0，false表示结果非0
     * @note 常用于引用计数，判断是否需要释放资源
     */
    bool decrement_and_test_zero() noexcept {
        return atomic_dec_and_test(&value_);
    }
    
    /**
     * @brief 原子自增1并测试结果是否为0
     * @return true表示结果为0，false表示结果非0
     */
    bool increment_and_test_zero() noexcept {
        return atomic_inc_and_test(&value_);
    }
    
    /**
     * @brief 原子减法并测试结果是否为0
     * @param arg 要减的值
     * @return true表示结果为0，false表示结果非0
     */
    bool subtract_and_test_zero(value_type arg) noexcept {
        return atomic_sub_and_test(arg, &value_);
    }
    
    /**
     * @brief 原子加法并测试结果是否为负数
     * @param arg 要加的值
     * @return true表示结果为负数，false表示结果非负
     */
    bool add_and_test_negative(value_type arg) noexcept {
        return atomic_add_negative(arg, &value_);
    }
    
    /**
     * @brief 获取底层atomic_t的引用（高级用法）
     * @return 底层atomic_t的可修改引用
     * @warning 直接操作底层类型需要了解其实现细节
     */
    atomic_t& get_atomic() noexcept { return value_; }
    
    /**
     * @brief 获取底层atomic_t的常量引用（高级用法）
     * @return 底层atomic_t的常量引用
     */
    const atomic_t& get_atomic() const noexcept { return value_; }
    
private:
    mutable atomic_t value_;  // 底层原子变量，mutable允许在const方法中修改
};

// 类型别名，提高代码可读性
using AtomicInt = Atomic;      // 原子整数类型别名
using AtomicCounter = Atomic;  // 原子计数器类型别名

/**
 * @brief 编译期类型检查工具
 * @tparam T 要检查的类型
 * @return true表示T是Atomic类型，false表示不是
 */
template<typename T>
struct is_atomic : std::is_same<T, Atomic> {};

// C++11兼容版本（不使用变量模板）
template<typename T>
struct is_atomic_value {
    static const bool value = is_atomic<T>::value;
};

} // namespace tinylib

#endif // TINYLIB_ATOMIC_H
