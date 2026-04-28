#ifndef TINYLIB_HASH_FUN_H
#define TINYLIB_HASH_FUN_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件提供了各种类型的哈希函数实现，用于哈希表等数据结构。
// 支持字符串、字符、整数等基本类型的哈希计算。
//
// 主要功能：
// 1. 提供通用哈希函数模板
// 2. 字符串哈希函数（多种算法）
// 3. 基本类型（char、int、long等）的哈希函数
// 4. 指针类型的哈希函数
// 5. 高性能的magic_string_hash算法
//
// 使用注意事项：
// 1. hash和hash_new提供了两种不同的字符串哈希算法
// 2. hash使用DJBX33A算法，分布较均匀
// 3. hash_new使用Jenkins hash算法，性能更好
// 4. magic_string_hash与hash_new算法相同，提供更好的命名
// 5. 基本类型的哈希直接返回值本身
// 6. 所有哈希函数都是无状态的，可以安全地并发使用
// 7. 字符串哈希返回0时会转换为1，避免0值

#include <cstdint>
#include <iostream>
#include <string>

namespace tinylib {

/**
 * @brief 通用哈希函数模板（需要特化）
 * @tparam Key 键类型
 */
template <class Key> 
struct Hash {};

/**
 * @brief 新版哈希函数模板（需要特化）
 * @tparam Key 键类型
 */
template <class Key> 
struct HashNew {};

/**
 * @brief 字符串哈希函数（DJBX33A算法的简化版）
 * @param str C风格字符串
 * @return 哈希值
 * @note 使用简单的乘法和加法，速度快但分布一般
 */
inline size_t HashString(const char* str) {
  unsigned long hash_value = 0;
  for (; *str; ++str) {
    hash_value = 5 * hash_value + *str;
  }
  return static_cast<size_t>(hash_value);
}

/**
 * @brief std::string的哈希函数特化（ELF Hash算法）
 * @note 使用ELF Hash算法，分布均匀，适合哈希表
 */
template <> 
struct Hash<std::string> {
  size_t operator()(const std::string& str) const {
    size_t hash_value = 0;
    size_t high_bits = 0;
    const char* key = str.c_str();
    size_t key_length = str.length();
    const char* end = key + key_length;
    
    while (key < end) {
      hash_value = (hash_value << 4) + *key++;
      if ((high_bits = (hash_value & 0xF0000000))) {
        hash_value = hash_value ^ (high_bits >> 24);
        hash_value = hash_value ^ high_bits;
      }
    }
    return hash_value;
  }
};

/**
 * @brief std::string的新版哈希函数特化（Jenkins Hash算法）
 * @note 使用Jenkins Hash算法，性能优秀，分布均匀
 * @note 返回值为0时转换为1，避免0值
 */
template <> 
struct HashNew<std::string> {
  size_t operator()(const std::string& str) const {
    const char* ptr = str.c_str();
    size_t key_length = str.length();
    uint32_t hash_value = 0;

    while (key_length--) {
      hash_value += *ptr++;
      hash_value += (hash_value << 10);
      hash_value ^= (hash_value >> 6);
    }
    hash_value += (hash_value << 3);
    hash_value ^= (hash_value >> 11);
    hash_value += (hash_value << 15);

    return hash_value == 0 ? 1 : hash_value;
  }
};

/** @brief char*的哈希函数特化 */
template <> 
struct Hash<char*> {
  size_t operator()(const char* str) const { return HashString(str); }
};

/** @brief const char*的哈希函数特化 */
template <> 
struct Hash<const char*> {
  size_t operator()(const char* str) const { return HashString(str); }
};

/** @brief char的哈希函数特化 */
template <> 
struct Hash<char> {
  size_t operator()(char value) const { return value; }
};

/** @brief unsigned char的哈希函数特化 */
template <> 
struct Hash<unsigned char> {
  size_t operator()(unsigned char value) const { return value; }
};

/** @brief signed char的哈希函数特化 */
template <> 
struct Hash<signed char> {
  size_t operator()(signed char value) const { return value; }
};

/** @brief short的哈希函数特化 */
template <> 
struct Hash<short> {
  size_t operator()(short value) const { return value; }
};

/** @brief unsigned short的哈希函数特化 */
template <> 
struct Hash<unsigned short> {
  size_t operator()(unsigned short value) const { return value; }
};

/** @brief int的哈希函数特化 */
template <> 
struct Hash<int> {
  size_t operator()(int value) const { return value; }
};

/** @brief unsigned int的哈希函数特化 */
template <> 
struct Hash<unsigned int> {
  size_t operator()(unsigned int value) const { return value; }
};

/** @brief long的哈希函数特化 */
template <> 
struct Hash<long> {
  size_t operator()(long value) const { return value; }
};

/** @brief unsigned long的哈希函数特化 */
template <> 
struct Hash<unsigned long> {
  size_t operator()(unsigned long value) const { return value; }
};

/**
 * @brief 高性能字符串哈希函数（Jenkins Hash算法）
 * 
 * 提供与HashNew<std::string>相同的算法实现，但使用更直观的命名。
 * 适合需要高性能字符串哈希的场景。
 * 
 * @note 使用Jenkins Hash算法，性能优秀，分布均匀
 * @note 返回值为0时转换为1，避免0值
 */
struct MagicStringHash {
  size_t operator()(const std::string& str) const {
    const char* ptr = str.c_str();
    size_t key_length = str.length();
    uint32_t hash_value = 0;

    while (key_length--) {
      hash_value += *ptr++;
      hash_value += (hash_value << 10);
      hash_value ^= (hash_value >> 6);
    }
    hash_value += (hash_value << 3);
    hash_value ^= (hash_value >> 11);
    hash_value += (hash_value << 15);

    return hash_value == 0 ? 1 : hash_value;
  }
};

// Backward-compatibility aliases
// hash_new<T> is the old name for MagicStringHash (string only).
template <typename T>
struct hash_new : public MagicStringHash {};

// magic_string_hash is also an alias used in some legacy code.
using magic_string_hash = MagicStringHash;

}  // namespace tinylib

#endif  // TINYLIB_HASH_FUN_H
