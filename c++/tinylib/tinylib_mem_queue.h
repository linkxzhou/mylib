#ifndef TINYLIB_TC_MEM_QUEUE_H
#define TINYLIB_TC_MEM_QUEUE_H

#include <string>

namespace tinylib {

// Copyright (c) 2025 tinylib
// 
// 文件功能：
// 本文件提供了内存循环队列的实现。
// 支持多线程环境下的并发读写操作，适用于高性能的生产者-消费者场景。
//
// 主要功能：
// 1. 内存循环队列，支持同时读写的线程安全操作
// 2. 基于共享内存的队列实现
// 3. 支持字符串和二进制数据的存储
// 4. 提供队列状态查询（满、空、元素个数等）
// 5. 支持队列的创建和连接操作
//
// 使用注意事项：
// 1. 请不要直接使用该类，建议通过jmem来使用
// 2. 不能使用kill命令进行不正常的退出，否则可能导致数据不一致
// 3. 基于共享内存实现，需要注意内存管理
// 4. 线程安全，但需要正确的初始化和清理
// 5. 支持进程间通信

/**
 * @brief 内存循环队列类
 * 
 * 提供基于共享内存的循环队列实现，支持多线程并发访问。
 * 适用于高性能的生产者-消费者场景。
 */
class MemQueue
 {
 public:
  /**
   * @brief 构造函数
   */
  MemQueue();

  /**
   * @brief 析构函数
   */
  ~MemQueue() = default;

  /**
   * @brief 初始化队列
   * @param addr 指向可用空间的指针
   * @param size 空间大小
   */
  void Create(void* addr, size_t size);

  /**
   * @brief 连接到已存在的队列
   * @param addr 指向可用空间的指针
   * @param size 空间大小
   */
  void Connect(void* addr, size_t size);

  /**
   * @brief 从队列前端弹出数据
   * @param out 输出数据块
   * @return true表示成功，false表示失败（队列为空或其他错误）
   */
  bool PopFront(std::string& out);

  /**
   * @brief 向队列后端推入数据
   * @param in 输入数据块
   * @return true表示成功，false表示失败（队列已满）
   */
  bool PushBack(const std::string& in);

  /**
   * @brief 向队列后端推入数据
   * @param data 输入数据指针
   * @param size 输入数据长度
   * @return true表示成功，false表示失败（队列已满）
   */
  bool PushBack(const char* data, size_t size);

  /**
   * @brief 检查队列是否已满
   * @param size 待插入数据长度
   * @return true表示已满，false表示未满
   */
  bool IsFull(size_t size);

  /**
   * @brief 检查队列是否为空
   * @return true表示为空，false表示非空
   */
  bool IsEmpty();

  /**
   * @brief 获取队列元素个数（注意：多线程环境下不保证完全准确）
   * @return 元素个数
   */
  size_t ElementCount();

  /**
   * @brief 获取队列长度（字节数）
   * 小于总可存储长度（总存储长度包含了控制块）
   * @return 队列长度
   */
  size_t QueueSize();

  /**
   * @brief 获取总内存长度
   * @return 总内存长度
   */
  size_t MemSize() const { return size_; }

 protected:
  /**
   * @brief 修改绝对地址的值
   * @param modify_addr 需要被修改的地址
   * @param modify_value 替换的值
   */
  void Update(void* modify_addr, size_t modify_value);

  /**
   * @brief 修改绝对地址的值
   * @param modify_addr 需要被修改的地址
   * @param modify_value 替换的值
   */
  void Update(void* modify_addr, bool modify_value);

  /**
   * @brief 修改更新到内存中
   * @param update 是否立即更新
   */
  void DoUpdate(bool update = false);

 private:
  /**
   * @brief 队列控制结构
   */
  struct ControlBlock {
    size_t mem_size;     // 内存大小
    size_t top_index;    // 顶部元素索引
    size_t bot_index;    // 底部元素索引
    size_t push_count;   // 队列中加入元素的个数
    size_t pop_count;    // 队列中弹出元素的个数
  } __attribute__((packed));

  /**
   * @brief 需要修改的地址信息
   */
  struct ModifyData {
    size_t modify_addr;   // 修改的地址
    char bytes;           // 字节数
    size_t modify_value;  // 值
  } __attribute__((packed));

  /**
   * @brief 修改数据块头部
   */
  struct ModifyHead {
    char modify_status;           // 修改状态: 0:目前没有在修改, 1: 开始准备修改, 2:修改完成, 没有copy到内存中
    size_t now_index;             // 更新的目前索引号, 不能超过10个
    ModifyData modify_data[5];    // 一次最多5个修改
  } __attribute__((packed));

  // 队列控制块（内存开始处）
  ControlBlock* ctrl_block_;

  // 内存数据地址
  void* addr_;

  // 总共内存
  size_t size_;

  // 修改数据块
  ModifyHead* modify_head_;
};

// Compatibility aliases for legacy code
using Q_MemQueue = MemQueue;

}  // namespace tinylib

#endif  // TINYLIB_TC_MEM_QUEUE_H
