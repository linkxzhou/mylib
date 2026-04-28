#ifndef TINYLIB_SQUEUE_H
#define TINYLIB_SQUEUE_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件实现了基于共享内存的循环队列，用于进程间的高效数据交换。
// 支持变长数据的存储，使用循环缓冲区实现。
//
// 主要功能：
// 1. 共享内存循环队列
// 2. 支持变长数据存储
// 3. 支持队列的创建和附加
// 4. 支持push和pop操作
// 5. 自动处理循环缓冲区边界
// 6. 支持空间检查和大小查询
//
// 使用注意事项：
// 1. 需要在共享内存上使用
// 2. 创建时使用create()，附加时使用attach()
// 3. 缓冲区大小必须大于sizeof(Header)+MarkLen+ReserveLen
// 4. 使用循环缓冲区，数据可能跨越缓冲区边界
// 5. 不是线程安全的，需要外部同步
// 6. ReserveLen用于防止队列满时的边界问题
// 7. MarkLen用于存储每个数据块的长度

#include "tinylib_exception.h"
#include <cassert>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace tinylib {

/**
 * @brief 共享内存循环队列
 * 
 * 基于共享内存的循环队列实现，用于进程间高效数据交换。
 * 支持变长数据的存储。
 */
class SQueue {
public:
  /**
   * @brief 构造函数
   */
  SQueue() : header_(nullptr), data_(nullptr) {}

  /**
   * @brief 析构函数
   */
  ~SQueue() {
    header_ = nullptr;
    data_ = nullptr;
  }

  /**
   * @brief 附加到已存在的共享内存队列
   * @param buffer 共享内存缓冲区指针
   * @param buffer_size 缓冲区大小
   * @throw Exception 如果参数错误或数据不一致
   */
  void Attach(char* buffer, unsigned long buffer_size) {
    if (buffer_size <= sizeof(Header) + kMarkLen + kReserveLen) {
      throw Exception("SQueue::Attach fail: buffer_size is too small");
    }

    header_ = reinterpret_cast<Header*>(buffer);
    data_ = buffer + sizeof(Header);
    
    if (header_->buffer_size != buffer_size - sizeof(Header)) {
      throw Exception(
          "SQueue::Attach fail: buffer_size mismatch");
    }
    if (header_->reserve_len != kReserveLen) {
      throw Exception("SQueue::Attach fail: reserve_len mismatch");
    }
    if (header_->begin >= header_->buffer_size) {
      throw Exception(
          "SQueue::Attach fail: begin >= buffer_size");
    }
    if (header_->end > buffer_size - sizeof(Header)) {
      throw Exception(
          "SQueue::Attach fail: end > buffer_size");
    }
  }

  /**
   * @brief 创建新的共享内存队列
   * @param buffer 共享内存缓冲区指针
   * @param buffer_size 缓冲区大小
   * @throw Exception 如果缓冲区太小
   */
  void Create(char* buffer, unsigned long buffer_size) {
    if (buffer_size <= sizeof(Header) + kMarkLen + kReserveLen) {
      throw Exception("SQueue::Create fail: buffer_size is too small");
    }

    header_ = reinterpret_cast<Header*>(buffer);
    data_ = buffer + sizeof(Header);
    header_->buffer_size = buffer_size - sizeof(Header);
    header_->reserve_len = kReserveLen;
    header_->begin = 0;
    header_->end = 0;
    header_->num = 0;
  }

  /**
   * @brief 从队列中弹出数据
   * @param buffer 输出参数，存储弹出的数据
   * @return true表示成功弹出数据
   */
  bool Pop(std::string& buffer) {
    unsigned long end = header_->end;
    unsigned tmp_num = 0;
    
    if (header_->begin == end) {
      header_->num = 0;
      return false;
    } else if (header_->begin < end) {
      // 数据在连续区域
      assert(header_->begin + kMarkLen < end);
      unsigned long len = GetLen(data_ + header_->begin);
      assert(header_->begin + kMarkLen + len <= end);

      buffer.assign(data_ + header_->begin + kMarkLen, len);
      header_->begin += len + kMarkLen;
      tmp_num = header_->num;
      if (tmp_num > 0) {
        header_->num = tmp_num - 1;
      }
    } else {
      // 数据跨越缓冲区边界
      assert(end + kReserveLen <= header_->begin);
      unsigned long len = 0;
      unsigned long new_begin = 0;
      char* data_from = nullptr;
      char* data_to = nullptr;
      assert(header_->begin < header_->buffer_size);
      
      if (header_->begin + kMarkLen > header_->buffer_size) {
        // 长度标记跨越边界
        char tmp[16];
        memcpy(tmp, data_ + header_->begin,
               header_->buffer_size - header_->begin);
        memcpy(tmp + header_->buffer_size - header_->begin, data_,
               header_->begin + kMarkLen - header_->buffer_size);
        len = GetLen(tmp);
        data_from = data_ + (header_->begin + kMarkLen - header_->buffer_size);
        new_begin = header_->begin + kMarkLen - header_->buffer_size + len;
        assert(new_begin <= end);
      } else {
        // 长度标记在连续区域
        len = GetLen(data_ + header_->begin);
        data_from = data_ + header_->begin + kMarkLen;
        if (data_from == data_ + header_->buffer_size) {
          data_from = data_;
        }
        if (header_->begin + kMarkLen + len < header_->buffer_size) {
          new_begin = header_->begin + kMarkLen + len;
        } else {
          new_begin = header_->begin + kMarkLen + len - header_->buffer_size;
          assert(new_begin <= end);
        }
      }
      data_to = data_ + new_begin;

      if (data_to > data_from) {
        assert(data_to - data_from == static_cast<long>(len));
        buffer.assign(data_from, len);
      } else {
        buffer.assign(data_from, data_ + header_->buffer_size - data_from);
        buffer.append(data_, data_to - data_);
        assert(header_->buffer_size - (data_from - data_to) == len);
      }
      header_->begin = new_begin;
      tmp_num = header_->num;
      if (tmp_num > 0) {
        header_->num = tmp_num - 1;
      }
    }

    return true;
  }

  /**
   * @brief 向队列中推入数据
   * @param buffer 要推入的数据
   * @return true表示成功推入数据
   */
  bool Push(const std::string& buffer) {
    return Push(buffer.c_str(), buffer.length());
  }

  /**
   * @brief 向队列中推入数据
   * @param buffer 要推入的数据指针
   * @param len 数据长度
   * @return true表示成功推入数据
   */
  bool Push(const char* buffer, unsigned long len) {
    if (len == 0) {
      return true;
    }
    
    unsigned long begin = header_->begin;
    
    // 检查空间是否足够
    if (header_->end == begin) {
      header_->num = 0;
      if (kMarkLen + len + kReserveLen > header_->buffer_size) {
        return false;
      }
    } else if (header_->end > begin) {
      assert(begin + kMarkLen < header_->end);
      if (header_->buffer_size - header_->end + begin <
          kMarkLen + len + kReserveLen) {
        return false;
      }
    } else {
      assert(header_->end + kReserveLen <= begin);
      if (begin - header_->end < kMarkLen + len + kReserveLen) {
        return false;
      }
    }

    // 长度标记跨越边界
    if (header_->end + kMarkLen > header_->buffer_size) {
      char tmp[16];
      SetLen(tmp, len);
      memcpy(data_ + header_->end, tmp,
             header_->buffer_size - header_->end);
      memcpy(data_, tmp + header_->buffer_size - header_->end,
             header_->end + kMarkLen - header_->buffer_size);
      memcpy(data_ + header_->end + kMarkLen - header_->buffer_size, buffer,
             len);
      header_->end = len + header_->end + kMarkLen - header_->buffer_size;
      assert(header_->end + kReserveLen <= begin);
      header_->num++;
    }
    // 数据跨越边界
    else if (header_->end + kMarkLen + len > header_->buffer_size) {
      SetLen(data_ + header_->end, len);
      memcpy(data_ + header_->end + kMarkLen, buffer,
             header_->buffer_size - header_->end - kMarkLen);
      memcpy(data_, buffer + header_->buffer_size - header_->end - kMarkLen,
             len - (header_->buffer_size - header_->end - kMarkLen));
      header_->end = len - (header_->buffer_size - header_->end - kMarkLen);
      assert(header_->end + kReserveLen <= begin);
      header_->num++;
    } else {
      // 数据在连续区域
      SetLen(data_ + header_->end, len);
      memcpy(data_ + header_->end + kMarkLen, buffer, len);
      header_->end = (header_->end + kMarkLen + len) % header_->buffer_size;
      header_->num++;
    }
    return true;
  }

  /**
   * @brief 检查队列是否为空
   * @return true表示队列为空
   */
  bool Empty() const {
    unsigned long end = header_->end;
    return header_->begin == end;
  }

  /**
   * @brief 检查队列是否已满（无法容纳指定长度的数据）
   * @param len 要检查的数据长度
   * @return true表示队列已满
   */
  bool Full(unsigned long len) const {
    unsigned long begin = header_->begin;
    if (len == 0) {
      return false;
    }

    if (header_->end == begin) {
      if (len + kMarkLen + kReserveLen > header_->buffer_size) {
        return true;
      }
      return false;
    } else if (header_->end > begin) {
      assert(begin + kMarkLen < header_->end);
      return header_->buffer_size - header_->end + begin <
             kMarkLen + len + kReserveLen;
    }
    assert(header_->end + kReserveLen <= begin);
    return (begin - header_->end < kMarkLen + len + kReserveLen);
  }

  /**
   * @brief 获取队列中的元素数量
   * @return 元素数量
   */
  unsigned long Size() const {
    if (Empty()) {
      header_->num = 0;
    }
    return header_->num;
  }

private:
  /**
   * @brief 从缓冲区读取长度
   * @param buf 缓冲区指针
   * @return 长度值
   */
  unsigned long GetLen(char* buf) const {
    unsigned long length = 0;
    memcpy(static_cast<void*>(&length), buf, kMarkLen);
    return length;
  }

  /**
   * @brief 向缓冲区写入长度
   * @param buf 缓冲区指针
   * @param length 长度值
   */
  void SetLen(char* buf, unsigned long length) {
    memcpy(buf, static_cast<void*>(&length), kMarkLen);
  }

private:
  static constexpr unsigned long kReserveLen = 8;  // 保留空间长度
  static constexpr unsigned long kMarkLen = sizeof(unsigned long);  // 长度标记大小

  /**
   * @brief 队列头结构
   */
  struct Header {
    unsigned long buffer_size;   // 缓冲区大小
    unsigned long reserve_len;   // 保留空间长度（必须为8）
    unsigned long begin;         // 队列头位置
    unsigned long end;           // 队列尾位置
    unsigned long num;           // 元素数量
  };

  Header* header_;  // 队列头指针
  char* data_;      // 数据区指针
};

// Compatibility aliases for legacy code
using Q_SQueue = SQueue;

}  // namespace tinylib
#endif  // TINYLIB_SQUEUE_H
