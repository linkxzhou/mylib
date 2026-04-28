#ifndef TINYLIB_TC_DES_H_
#define TINYLIB_TC_DES_H_

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件实现了DES和3DES加密解密功能，提供标准的DES/3DES-ECB模式加密。
//
// 主要功能：
// 1. DES加密和解密
// 2. 3DES加密和解密（仅支持ECB模式）
// 3. 自动填充和去填充
//
// 使用注意事项：
// 1. DES使用8字节密钥，不足8字节补0x00，超过8字节只取前8字节
// 2. 3DES使用24字节密钥，不足24字节补0x00，超过24字节只取前24字节
// 3. 数据不足8字节倍数时自动填充：第1字节填0x01，第2字节填0x02，以此类推
// 4. 数据正好是8字节倍数时，额外填充8个0x08
// 5. 密钥不能为null或空字符串
// 6. 解密失败时返回空字符串

#include "tinylib_exception.h"
#include <stdint.h>
#include <string>

namespace tinylib {
/**
 * @brief DES加密异常类
 */
struct DesException : public Exception {
  explicit DesException(const std::string& buffer) : Exception(buffer) {}
  ~DesException() noexcept {}
};

/**
 * @brief DES/3DES加密解密类
 * 
 * 提供标准的DES和3DES加密解密功能。
 * 代码基于d3des.h和d3des.c修改而来。
 */
class Des {
public:
  /**
   * @brief DES加密
   * @param key 密钥（8字节）
   * @param sIn 输入数据buffer
   * @param iInlen 输入数据长度
   * @return 加密后的数据
   */
  static std::string Encrypt(const char* key, const char* sIn, size_t iInlen);

  /**
   * @brief DES解密
   * @param key 密钥（8字节）
   * @param sIn 输入数据buffer
   * @param iInlen 输入数据长度
   * @return 解密后的数据，解密失败返回空字符串
   */
  static std::string Decrypt(const char* key, const char* sIn, size_t iInlen);

  /**
   * @brief 3DES加密
   * @param key 密钥（24字节）
   * @param sIn 输入数据buffer
   * @param iInlen 输入数据长度
   * @return 加密后的数据
   */
  static std::string Encrypt3(const char* key, const char* sIn, size_t iInlen);

  /**
   * @brief 3DES解密
   * @param key 密钥（24字节）
   * @param sIn 输入数据buffer
   * @param iInlen 输入数据长度
   * @return 解密后的数据，解密失败返回空字符串
   */
  static std::string Decrypt3(const char* key, const char* sIn, size_t iInlen);

  /**
   * @brief 加密/解密模式枚举
   */
  enum {
    kEncrypt = 0,  // 加密模式
    kDecrypt = 1   // 解密模式
  };

protected:
  /**
   * @brief 生成DES密钥
   * @param key 密钥值
   * @param mode 模式（0表示加密，1表示解密）
   * @param k 输出的密钥数组
   */
  static void DesKey(const char* key, short mode, uint32_t* k);

  /**
   * @brief DES加密/解密核心函数
   * @param from 输入的8字节数据
   * @param to 输出的8字节数据
   * @param KnL 密钥数组
   */
  static void DesCore(const char* from, char* to, uint32_t* KnL);

  /**
   * @brief 生成3DES密钥
   * @param key 密钥值
   * @param mode 模式（0表示加密，1表示解密）
   * @param KnL 第一个密钥数组
   * @param KnR 第二个密钥数组
   * @param Kn3 第三个密钥数组
   */
  static void Des3Key(const char* key, short mode, uint32_t* KnL, 
                      uint32_t* KnR, uint32_t* Kn3);

  /**
   * @brief 3DES加密/解密核心函数
   * @param from 输入的8字节数据
   * @param into 输出的8字节数据
   * @param KnL 第一个密钥数组
   * @param KnR 第二个密钥数组
   * @param Kn3 第三个密钥数组
   */
  static void Des3Core(const char* from, char* into, uint32_t* KnL, 
                       uint32_t* KnR, uint32_t* Kn3);

private:
  static void CookKey(uint32_t* raw1, uint32_t* k);
  static void Scrunch(const char* outof, uint32_t* into);
  static void Unscrunch(uint32_t* outof, char* into);
  static void DesFunc(uint32_t* block, uint32_t* keys);
};

}  // namespace tinylib

#endif  // TINYLIB_TC_DES_H_
