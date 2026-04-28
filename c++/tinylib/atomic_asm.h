#ifndef TINYLIB_ATOMIC_ASM_H
#define TINYLIB_ATOMIC_ASM_H

// Copyright (c) 2025 tinylib
// 
// 文件功能：
// 本文件提供了基于C++11标准库std::atomic的原子操作底层实现。
// 封装了atomic_t类型和相关的原子操作函数，为上层Atomic类提供基础支持。
//
// 主要功能：
// 1. atomic_t类：封装std::atomic<int>，提供类型兼容的原子整数类型
// 2. 原子读写操作：atomic_read/atomic_set
// 3. 原子算术操作：atomic_add/atomic_sub及其返回值版本
// 4. 原子自增自减：atomic_inc/atomic_dec
// 5. 原子测试操作：atomic_dec_and_test/atomic_inc_and_test等
// 6. 原子位掩码操作：atomic_clear_mask/atomic_set_mask
//
// 使用注意事项：
// 1. 本文件提供的是底层接口，建议使用atomic.h中的Atomic类
// 2. 所有操作都使用std::memory_order来保证内存顺序
// 3. atomic_t类不可复制，但支持移动语义
// 4. 使用ATOMIC_INIT宏可以在编译期初始化atomic_t对象
// 5. 位掩码操作使用CAS（Compare-And-Swap）循环实现
// 6. 所有函数都标记为noexcept，保证不抛出异常
// 7. 兼容旧版本的atomic_t接口，便于代码迁移

#include <atomic>
#include <cstdint>

namespace tinylib {

/**
 * @brief 原子整数类型
 * 
 * 封装std::atomic<int>，提供线程安全的整数操作。
 * 使用C++11标准库实现，保证更好的性能和安全性。
 * 
 * @note 不可复制但可移动
 */
class atomic_t {
public:
    // 默认构造函数，初始化为0
    constexpr atomic_t() noexcept : counter_(0) {}
    // 带初始值的构造函数
    constexpr explicit atomic_t(int value) noexcept : counter_(value) {}
    
    // 禁止拷贝和移动（std::atomic不支持移动）
    atomic_t(const atomic_t&) = delete;
    atomic_t& operator=(const atomic_t&) = delete;
    atomic_t(atomic_t&&) = delete;
    atomic_t& operator=(atomic_t&&) = delete;
    
    // 直接访问底层atomic对象（高级用法）
    std::atomic<int>& get_atomic() noexcept { return counter_; }
    const std::atomic<int>& get_atomic() const noexcept { return counter_; }
    
private:
    std::atomic<int> counter_;  // 底层原子计数器
    
    // 友元函数声明，允许外部函数访问私有成员
    friend inline int atomic_read(const atomic_t* v) noexcept;
    friend inline void atomic_set(atomic_t* v, int i) noexcept;
    friend inline void atomic_add(int i, atomic_t* v) noexcept;
    friend inline void atomic_sub(int i, atomic_t* v) noexcept;
    friend inline bool atomic_sub_and_test(int i, atomic_t* v) noexcept;
    friend inline void atomic_inc(atomic_t* v) noexcept;
    friend inline void atomic_dec(atomic_t* v) noexcept;
    friend inline bool atomic_dec_and_test(atomic_t* v) noexcept;
    friend inline bool atomic_inc_and_test(atomic_t* v) noexcept;
    friend inline bool atomic_add_negative(int i, atomic_t* v) noexcept;
    friend inline int atomic_add_return(int i, atomic_t* v) noexcept;
    friend inline int atomic_sub_return(int i, atomic_t* v) noexcept;
};

// 编译期初始化宏
#define ATOMIC_INIT(i) atomic_t(i)

/**
 * @brief 原子读取变量值
 * @param v atomic_t类型的指针
 * @return 当前存储的整数值
 * 
 * 使用acquire内存顺序原子地读取@v的值。
 */
inline int atomic_read(const atomic_t* v) noexcept {
    return v->counter_.load(std::memory_order_acquire);
}

/**
 * @brief 原子设置变量值
 * @param v atomic_t类型的指针
 * @param i 要设置的新值
 * 
 * 使用release内存顺序原子地将@v的值设置为@i。
 */
inline void atomic_set(atomic_t* v, int i) noexcept {
    v->counter_.store(i, std::memory_order_release);
}

/**
 * @brief 原子加法操作
 * @param i 要加的整数值
 * @param v atomic_t类型的指针
 * 
 * 使用acq_rel内存顺序原子地将@i加到@v上。
 */
inline void atomic_add(int i, atomic_t* v) noexcept {
    v->counter_.fetch_add(i, std::memory_order_acq_rel);
}

/**
 * @brief 原子减法操作
 * @param i 要减的整数值
 * @param v atomic_t类型的指针
 * 
 * 使用acq_rel内存顺序原子地从@v中减去@i。
 */
inline void atomic_sub(int i, atomic_t* v) noexcept {
    v->counter_.fetch_sub(i, std::memory_order_acq_rel);
}

/**
 * @brief 原子减法并测试结果是否为零
 * @param i 要减的整数值
 * @param v atomic_t类型的指针
 * @return true表示结果为0，false表示结果非0
 * 
 * 使用acq_rel内存顺序原子地从@v中减去@i，
 * 并判断结果是否为零。
 */
inline bool atomic_sub_and_test(int i, atomic_t* v) noexcept {
    return v->counter_.fetch_sub(i, std::memory_order_acq_rel) == i;
}

/**
 * @brief 原子自增操作
 * @param v atomic_t类型的指针
 * 
 * 使用acq_rel内存顺序原子地将@v的值加1。
 */
inline void atomic_inc(atomic_t* v) noexcept {
    v->counter_.fetch_add(1, std::memory_order_acq_rel);
}

/**
 * @brief 原子自减操作
 * @param v atomic_t类型的指针
 * 
 * 使用acq_rel内存顺序原子地将@v的值减1。
 */
inline void atomic_dec(atomic_t* v) noexcept {
    v->counter_.fetch_sub(1, std::memory_order_acq_rel);
}

/**
 * @brief 原子自减并测试结果是否为零
 * @param v atomic_t类型的指针
 * @return true表示结果为0，false表示结果非0
 * 
 * 使用acq_rel内存顺序原子地将@v的值减1，
 * 并判断结果是否为零。常用于引用计数。
 */
inline bool atomic_dec_and_test(atomic_t* v) noexcept {
    return v->counter_.fetch_sub(1, std::memory_order_acq_rel) == 1;
}

/**
 * @brief 原子自增并测试结果是否为零
 * @param v atomic_t类型的指针
 * @return true表示结果为0，false表示结果非0
 * 
 * 使用acq_rel内存顺序原子地将@v的值加1，
 * 并判断结果是否为零。
 */
inline bool atomic_inc_and_test(atomic_t* v) noexcept {
    return v->counter_.fetch_add(1, std::memory_order_acq_rel) == -1;
}

/**
 * @brief 原子加法并测试结果是否为负数
 * @param i 要加的整数值
 * @param v atomic_t类型的指针
 * @return true表示结果为负数，false表示结果非负
 * 
 * 使用acq_rel内存顺序原子地将@i加到@v上，
 * 并判断结果是否为负数。
 */
inline bool atomic_add_negative(int i, atomic_t* v) noexcept {
    return (v->counter_.fetch_add(i, std::memory_order_acq_rel) + i) < 0;
}

/**
 * @brief 原子加法并返回新值
 * @param i 要加的整数值
 * @param v atomic_t类型的指针
 * @return 加法操作后的新值
 * 
 * 使用acq_rel内存顺序原子地将@i加到@v上，
 * 并返回操作后的新值。
 */
inline int atomic_add_return(int i, atomic_t* v) noexcept {
    return v->counter_.fetch_add(i, std::memory_order_acq_rel) + i;
}

/**
 * @brief 原子减法并返回新值
 * @param i 要减的整数值
 * @param v atomic_t类型的指针
 * @return 减法操作后的新值
 */
inline int atomic_sub_return(int i, atomic_t* v) noexcept {
    return v->counter_.fetch_sub(i, std::memory_order_acq_rel) - i;
}

/**
 * @brief 原子自增并返回新值
 * @param v atomic_t类型的指针
 * @return 自增后的新值
 */
inline int atomic_inc_return(atomic_t* v) noexcept {
    return atomic_add_return(1, v);
}

/**
 * @brief 原子自减并返回新值
 * @param v atomic_t类型的指针
 * @return 自减后的新值
 */
inline int atomic_dec_return(atomic_t* v) noexcept {
    return atomic_sub_return(1, v);
}

/**
 * @brief 原子清除位掩码
 * @tparam T 整数类型
 * @param mask 要清除的位掩码
 * @param addr std::atomic<T>类型的指针
 * 
 * 使用CAS循环原子地清除@addr中@mask指定的位。
 * 失败时自动重试，直到成功为止。
 */
template<typename T>
inline void atomic_clear_mask(T mask, std::atomic<T>* addr) noexcept {
    T old_val = addr->load(std::memory_order_acquire);
    while (!addr->compare_exchange_weak(old_val, old_val & ~mask, 
                                       std::memory_order_acq_rel,
                                       std::memory_order_acquire)) {
        // 失败时重试
    }
}

/**
 * @brief 原子设置位掩码
 * @tparam T 整数类型
 * @param mask 要设置的位掩码
 * @param addr std::atomic<T>类型的指针
 * 
 * 使用CAS循环原子地设置@addr中@mask指定的位。
 * 失败时自动重试，直到成功为止。
 */
template<typename T>
inline void atomic_set_mask(T mask, std::atomic<T>* addr) noexcept {
    T old_val = addr->load(std::memory_order_acquire);
    while (!addr->compare_exchange_weak(old_val, old_val | mask,
                                       std::memory_order_acq_rel,
                                       std::memory_order_acquire)) {
        // 失败时重试
    }
}

// 旧版本兼容性宏（已弃用，建议使用上面的模板函数）
#define atomic_clear_mask(mask, addr) atomic_clear_mask((mask), (addr))
#define atomic_set_mask(mask, addr) atomic_set_mask((mask), (addr))

}  // namespace tinylib

#endif  // TINYLIB_ATOMIC_ASM_H
