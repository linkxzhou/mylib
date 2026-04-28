#ifndef TINYLIB_TIME_PROVIDER_H_
#define TINYLIB_TIME_PROVIDER_H_

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件实现了高精度时间提供器，用于提供线程安全的高精度时间。
// 支持TSC（Time Stamp Counter）优化，提供微秒级时间精度。
//
// 主要功能：
// 1. 单例模式的时间提供器
// 2. 高精度时间获取（秒、毫秒、微秒）
// 3. 后台线程定期更新时间缓存
// 4. TSC优化的时间计算
// 5. 线程安全的时间访问
//
// 使用注意事项：
// 1. 使用Create()获取单例实例
// 2. GetNow()获取秒级时间戳
// 3. GetNowMs()获取毫秒级时间戳
// 4. 内部使用双缓冲机制避免数据竞争

#include "tinylib_autoptr.h"
#include "tinylib_monitor.h"
#include "tinylib_thread.h"
#include <sys/time.h>
#include <string.h>
#include <string>

namespace tinylib {

class TimeProvider;
using TimeProviderPtr = AutoPtr<TimeProvider>;

/**
 * @brief 高精度时间提供器
 *
 * 提供线程安全的高精度时间服务。
 * 使用后台线程定期更新时间缓存，避免频繁调用系统时间函数。
 */
class TimeProvider : public Thread, public HandleBase {
public:
  /**
   * @brief 获取单例实例
   * @return TimeProvider指针
   */
  static TimeProvider* GetInstance();

  /**
   * @brief 构造函数
   */
  TimeProvider();

  /**
   * @brief 析构函数
   */
  ~TimeProvider() override;

  /**
   * @brief 获取当前时间（秒）
   * @return 当前时间戳（秒）
   */
  time_t GetNow();

  /**
   * @brief 获取当前时间（timeval结构）
   * @param tv 输出参数，存储时间
   */
  void GetNow(timeval* tv);

  /**
   * @brief 获取当前时间（毫秒）
   * @return 当前时间戳（毫秒）
   */
  int64_t GetNowMs();

  /**
   * @brief 获取CPU频率（MHz）
   * @return CPU频率
   */
  float CpuMhz();

protected:
  /**
   * @brief 线程运行函数
   */
  void run() override;

private:
  /**
   * @brief 设置TSC时间
   * @param tt 时间值
   */
  void SetTsc(timeval& tt);

  /**
   * @brief 添加时间偏移
   * @param tt 时间值
   * @param idx 缓冲区索引
   */
  void AddTimeOffset(timeval& tt, const int& idx);

private:
  static ThreadLock thread_lock_;     // 线程锁
  static TimeProviderPtr time_provider_; // 单例实例

  bool terminate_;     // 终止标志
  bool use_tsc_;       // 是否使用TSC

  float cpu_cycle_;    // CPU周期
  volatile int buffer_index_; // 当前缓冲区索引

  timeval time_buffer_[2]; // 双缓冲区
  uint64_t tsc_buffer_[2];  // TSC双缓冲区
};

// Compatibility aliases for legacy code

} // namespace tinylib
#endif
