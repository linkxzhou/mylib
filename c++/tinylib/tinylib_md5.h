#ifndef TINYLIB_TC_MD5_H
#define TINYLIB_TC_MD5_H

// Copyright (c) 2025 tinylib
// 
// 文件功能：
// 本文件提供了MD5消息摘要算法的实现。
// MD5是一种广泛使用的密码散列函数，可以产生一个128位（16字节）的散列值。
//
// 主要功能：
// 1. 字符串MD5计算：支持二进制和十六进制输出
// 2. 文件MD5计算：计算文件的MD5值
// 3. 二进制数据转十六进制字符串
//
// 使用注意事项：
// 1. MD5算法已被证明存在安全漏洞，不建议用于安全敏感场景
// 2. 仅适用于数据校验、文件标识等非安全场景
// 3. 所有方法都是静态方法，无需实例化
// 4. md5bin返回16字节二进制数据，md5str返回32字符十六进制字符串
// 5. 文件MD5计算会读取整个文件，大文件可能耗时较长

#include "tinylib_common.h"
#include <string>

namespace tinylib {

// 从字节数组中读取小端序无符号长整数
#ifndef GET_ULONG_LE
#define GET_ULONG_LE(n, b, i)                                                  \
  {                                                                            \
    (n) = ((unsigned long)(b)[(i)]) | ((unsigned long)(b)[(i) + 1] << 8) |     \
          ((unsigned long)(b)[(i) + 2] << 16) |                                \
          ((unsigned long)(b)[(i) + 3] << 24);                                 \
  }
#endif

// 将无符号长整数以小端序写入字节数组
#ifndef PUT_ULONG_LE
#define PUT_ULONG_LE(n, b, i)                                                  \
  {                                                                            \
    (b)[(i)] = (unsigned char)((n));                                           \
    (b)[(i) + 1] = (unsigned char)((n) >> 8);                                  \
    (b)[(i) + 2] = (unsigned char)((n) >> 16);                                 \
    (b)[(i) + 3] = (unsigned char)((n) >> 24);                                 \
  }
#endif

/**
 * @brief MD5消息摘要算法类
 * 
 * 提供静态方法计算字符串和文件的MD5值。
 * 所有方法都是线程安全的。
 */
class Md5 {
  using Pointer = unsigned char*;      // 指针类型别名
  using Uint2 = unsigned short int;    // 16位无符号整数
  using Uint4 = uint32_t;              // 32位无符号整数

  /**
   * @brief MD5上下文结构
   * 
   * 存储MD5计算过程中的中间状态。
   */
  struct Md5Context {
    Uint4 state[4];           // 状态变量 (ABCD)
    Uint4 count[2];           // 比特数，模 2^64（低位在前）
    unsigned char buffer[64]; // 输入缓冲区
  };

public:
  /**
   * @brief 计算字符串的MD5值，返回16字节二进制数据
   * @param str 输入字符串
   * @return 16字节的二进制MD5值
   */
  static std::string Md5Bin(const std::string& str);

  /**
   * @brief 计算字符串的MD5值，返回32字符十六进制字符串
   * @param str 输入字符串
   * @return 32字符的十六进制MD5字符串
   */
  static std::string Md5Str(const std::string& str);

  /**
   * @brief 计算文件的MD5值
   * @param file_name 要计算的文件名
   * @return 32字符的十六进制MD5字符串
   */
  static std::string Md5File(const std::string& file_name);

protected:
  /**
   * @brief 将二进制数据转换为十六进制字符串
   * @param buf 二进制数据指针
   * @param len 数据长度
   * @param sep 分隔符
   * @return 十六进制字符串
   */
  static std::string BinToStr(const void* buf, size_t len, 
                              const std::string& sep);

  /**
   * @brief 初始化MD5上下文
   * @param context MD5上下文指针
   */
  static void Md5Init(Md5Context* context);

  /**
   * @brief MD5块更新操作
   * 
   * 继续MD5消息摘要操作，处理另一个消息块，并更新上下文。
   * 
   * @param context MD5上下文指针
   * @param input 输入数据
   * @param input_len 输入数据长度
   */
  static void Md5Update(Md5Context* context, unsigned char* input,
                        unsigned int input_len);

  /**
   * @brief MD5最终化操作
   * 
   * 结束MD5消息摘要操作，写入消息摘要并清零上下文。
   * 
   * @param digest 输出MD5摘要（16字节）
   * @param context MD5上下文指针
   */
  static void Md5Final(unsigned char digest[16], Md5Context* context);

  /**
   * @brief MD5基本变换
   * 
   * 根据数据块转换状态。
   * 
   * @param ctx MD5上下文指针
   * @param data 数据块（64字节）
   */
  static void Md5Process(Md5Context* ctx, const unsigned char data[64]);

  /**
   * @brief 编码：将Uint4编码为unsigned char
   * 
   * 假设len是4的倍数。
   * 
   * @param output 输出缓冲区
   * @param input 输入数据
   * @param len 数据长度
   */
  static void Encode(unsigned char* output, Uint4* input, unsigned int len);

  /**
   * @brief 解码：将unsigned char解码为Uint4
   * 
   * 假设len是4的倍数。
   * 
   * @param output 输出缓冲区
   * @param input 输入数据
   * @param len 数据长度
   */
  static void Decode(Uint4* output, unsigned char* input, unsigned int len);

  /**
   * @brief 内存拷贝（尽可能使用标准memcpy）
   * @param output 输出缓冲区
   * @param input 输入缓冲区
   * @param len 拷贝长度
   */
  static void Md5Memcpy(Pointer output, Pointer input, unsigned int len);

  /**
   * @brief 内存设置（尽可能使用标准memset）
   * @param output 输出缓冲区
   * @param value 设置值
   * @param len 设置长度
   */
  static void Md5Memset(Pointer output, int value, unsigned int len);

  /**
   * @brief 填充常量
   */
  static unsigned char kPadding[64];
};

// Compatibility aliases for legacy code
using Q_Md5 = Md5;
using Q_MD5 = Md5;  // legacy upper-case variant

}  // namespace tinylib

#endif  // TINYLIB_TC_MD5_H
