#ifndef TINYLIB_CONSISTENT_HASH_H
#define TINYLIB_CONSISTENT_HASH_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件实现了一致性哈希算法（Consistent Hashing），用于分布式系统中的负载均衡。
// 通过将节点和键值映射到同一个哈希环上，实现节点的动态增删。
//
// 主要功能：
// 1. 添加节点到哈希环
// 2. 从哈希环中删除节点
// 3. 根据键值查找对应的节点索引
// 4. 使用MD5算法计算哈希值
// 5. 自动维护有序的哈希环
//
// 使用注意事项：
// 1. 节点添加后会自动排序，保证哈希环的有序性
// 2. 使用MD5算法计算哈希值，分布较为均匀
// 3. 查找节点使用二分查找，时间复杂度O(log n)
// 4. 需要依赖Q_md5.h文件提供MD5计算功能
// 5. 适用于缓存分片、数据库分库等场景
// 6. 节点增删时只影响部分数据，不会导致大量数据迁移

#include "tinylib_md5.h"
#include <algorithm>
#include <string>
#include <vector>

namespace tinylib {

/**
 * @brief 哈希环节点结构
 */
struct HashNode {
  unsigned int hash_code;  // 节点的哈希值
  unsigned int index;      // 节点的索引
};

/**
 * @brief 一致性哈希类
 * 
 * 实现一致性哈希算法，用于分布式系统中的负载均衡。
 * 支持节点的动态增删和快速查找。
 */
class ConsistentHash {
public:
  /**
   * @brief 默认构造函数
   */
  ConsistentHash() = default;

  /**
   * @brief 哈希值比较函数，用于排序
   * @param node1 第一个节点
   * @param node2 第二个节点
   * @return true表示node1的哈希值小于node2
   */
  static bool LessHash(const HashNode& node1, const HashNode& node2) {
    return node1.hash_code < node2.hash_code;
  }

  /**
   * @brief 添加节点到哈希环
   * @param node 节点标识字符串
   * @param index 节点索引
   * @return 节点的哈希值
   * @note 添加后会自动对哈希环进行排序
   */
  unsigned int AddNode(const std::string& node, unsigned int index) {
    HashNode item;
    item.hash_code = HashMd5(Md5::Md5Bin(node));
    item.index = index;
    hash_list_.push_back(item);

    std::sort(hash_list_.begin(), hash_list_.end(), LessHash);

    return item.hash_code;
  }

  /**
   * @brief 从哈希环中删除节点
   * @param node 节点标识字符串
   * @return 0表示成功，-1表示节点不存在
   */
  int RemoveNode(const std::string& node) {
    unsigned int hash_code = HashMd5(Md5::Md5Bin(node));
    for (auto it = hash_list_.begin(); it != hash_list_.end(); ++it) {
      if (it->hash_code == hash_code) {
        hash_list_.erase(it);
        return 0;
      }
    }
    return -1;
  }

  /**
   * @brief 根据键值查找对应的节点索引
   * @param key 键值字符串
   * @param index 输出参数，返回对应的节点索引
   * @return 0表示成功，-1表示哈希环为空
   * @note 使用二分查找算法，时间复杂度O(log n)
   */
  int GetIndex(const std::string& key, unsigned int& index) {
    unsigned int code = HashMd5(Md5::Md5Bin(key));
    if (hash_list_.empty()) {
      index = 0;
      return -1;
    }

    int low = 0;
    int high = static_cast<int>(hash_list_.size());

    // 如果哈希值小于或等于第一个节点，或大于最后一个节点，则返回第一个节点
    if (code <= hash_list_[0].hash_code ||
        code > hash_list_[high - 1].hash_code) {
      index = hash_list_[0].index;
      return 0;
    }

    // 二分查找
    while (low < high - 1) {
      int mid = (low + high) / 2;
      if (hash_list_[mid].hash_code > code) {
        high = mid;
      } else {
        low = mid;
      }
    }
    index = hash_list_[low + 1].index;
    return 0;
  }

private:
  /**
   * @brief 将MD5结果转换为无符号整数哈希值
   * @param md5_str MD5结果字符串（16字节）
   * @return 哈希值
   * @note 通过将MD5结果的四个32位整数进行XOR运算得到
   */
  unsigned int HashMd5(const std::string& md5_str) {
    const char* p = md5_str.c_str();
    // 将MD5的128位结果分为4个32位整数，然后进行XOR运算
    return (*reinterpret_cast<const int*>(p)) ^ 
           (*reinterpret_cast<const int*>(p + 4)) ^ 
           (*reinterpret_cast<const int*>(p + 8)) ^
           (*reinterpret_cast<const int*>(p + 12));
  }

  std::vector<HashNode> hash_list_;  // 哈希环节点列表，按哈希值排序
};

// Compatibility alias for legacy code
using Q_ConsistentHash = ConsistentHash;

}  // namespace tinylib

#endif  // TINYLIB_CONSISTENT_HASH_H
