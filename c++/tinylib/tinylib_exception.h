#ifndef TINYLIB_EXCEPTION_H
#define TINYLIB_EXCEPTION_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件提供了异常处理类Exception，继承自std::exception，用于统一的异常处理。
// 支持错误消息和错误码的封装，并提供堆栈回溯功能（可选）。
//
// 主要功能：
// 1. 封装错误消息和错误码
// 2. 支持errno错误码自动转换为错误描述
// 3. 提供堆栈回溯功能（通过backtrace）
// 4. 符合标准异常接口（what()方法）
//
// 使用注意事项：
// 1. 异常对象可以通过错误消息字符串构造
// 2. 可以传入errno错误码，自动转换为可读的错误描述
// 3. 堆栈回溯功能需要平台支持execinfo.h
// 4. 异常对象支持拷贝和移动语义
// 5. 使用getErrCode()获取错误码
// 6. 析构函数使用noexcept规范，符合C++11标准

#include <cerrno>
#include <execinfo.h>
#include <stdexcept>
#include <cstdlib>
#include <cstring>
#include <string>

namespace tinylib {

/**
 * @brief 异常基类
 * 
 * 提供统一的异常处理接口，支持错误消息和错误码的封装。
 * 继承自std::exception，符合标准异常处理规范。
 */
class Exception : public std::exception {
public:
  /**
   * @brief 构造函数，使用错误消息初始化
   * @param message 错误消息字符串
   */
  explicit Exception(const std::string& message) 
      : message_(message), error_code_(0) {}

  /**
   * @brief 构造函数，使用错误消息和errno错误码初始化
   * @param message 错误消息字符串
   * @param err errno错误码
   * @note 会自动将errno转换为可读的错误描述并附加到消息后
   */
  Exception(const std::string& message, int err) 
      : error_code_(err) {
    message_ = message + " :" + std::strerror(err);
  }

  /**
   * @brief 虚析构函数
   * @note 使用noexcept规范，符合C++11标准
   */
  virtual ~Exception() noexcept {}

  /**
   * @brief 获取异常描述信息
   * @return 异常消息的C字符串
   */
  virtual const char* what() const noexcept override { 
    return message_.c_str(); 
  }

  /**
   * @brief 获取错误码
   * @return errno错误码，如果没有则返回0
   */
  int GetErrorCode() const noexcept { 
    return error_code_; 
  }

private:
  /**
   * @brief 获取堆栈回溯信息
   * @note 将堆栈信息附加到错误消息中
   * @warning 需要平台支持execinfo.h
   */
  void GetBacktrace() {
    void* array[64];
    int size = backtrace(array, 64);
    char** symbols = backtrace_symbols(array, size);

    if (symbols != nullptr) {
      for (int i = 0; i < size; i++) {
        message_ += symbols[i];
        message_ += "\n";
      }
      std::free(symbols);
    }
  }

private:
  std::string message_;  // 错误消息
  int error_code_;       // 错误码
};

}  // namespace tinylib

#endif  // TINYLIB_EXCEPTION_H
