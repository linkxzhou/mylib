#ifndef TINYLIB_MMAP_H
#define TINYLIB_MMAP_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件封装了内存映射（mmap）功能，用于将文件映射到内存。
// 支持文件的创建、映射、解映射和同步操作。
//
// 主要功能：
// 1. 将文件映射到内存空间
// 2. 支持自动创建文件
// 3. 支持同步和异步刷新
// 4. RAII风格的资源管理
// 5. 支持所有权转移
// 6. 检测文件是否新创建
//
// 使用注意事项：
// 1. 默认拥有映射内存的所有权，析构时自动解映射
// 2. 可以通过setOwner(false)转移所有权
// 3. 文件不存在时会自动创建
// 4. 文件大小会自动调整为指定大小
// 5. msync()用于将内存修改刷新到磁盘
// 6. iscreate()可以判断文件是否是新创建的
// 7. 多线程环境下需要外部同步

#include "tinylib_exception.h"
#include <cassert>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>

namespace tinylib {

/**
 * @brief 内存映射异常类
 */
struct MmapException : public Exception {
  explicit MmapException(const std::string& message) 
      : Exception(message) {}
  MmapException(const std::string& message, int err) 
      : Exception(message, err) {}
  ~MmapException() noexcept {}
};

/**
 * @brief 内存映射封装类
 * 
 * 封装了mmap系统调用，提供RAII风格的内存映射管理。
 * 支持文件的自动创建和大小调整。
 */
class Mmap {
public:
  /**
   * @brief 构造函数
   * @param is_owner 是否拥有映射内存的所有权，默认true
   */
  explicit Mmap(bool is_owner = true)
      : is_owner_(is_owner), 
        addr_(nullptr), 
        length_(0), 
        is_create_(false) {}

  /**
   * @brief 析构函数，自动解映射
   */
  ~Mmap() {
    if (is_owner_) {
      munmap();
    }
  }

  /**
   * @brief 直接调用mmap进行内存映射
   * @param length 映射长度
   * @param prot 内存保护标志
   * @param flags 映射标志
   * @param fd 文件描述符
   * @param offset 文件偏移量，默认0
   * @throw MmapException 如果mmap失败
   */
  void mmap(size_t length, int prot, int flags, int fd, off_t offset = 0) {
    if (is_owner_) {
      munmap();
    }
    addr_ = ::mmap(nullptr, length, prot, flags, fd, offset);
    if (addr_ == reinterpret_cast<void*>(-1)) {
      addr_ = nullptr;
      throw MmapException("[Mmap::mmap] mmap error", errno);
    }
    length_ = length;
    is_create_ = false;
  }

  /**
   * @brief 将文件映射到内存
   * @param file_path 文件路径
   * @param length 映射长度
   * @throw MmapException 如果文件打开或mmap失败
   * @note 文件不存在时会自动创建
   * @note 文件大小会自动调整为指定大小
   */
  void mmap(const char* file_path, size_t length) {
    assert(length > 0);
    if (is_owner_) {
      munmap();
    }
    
    // 注意_bCreate的赋值位置：保证多线程同时访问时也能正确判断
    int fd = ::open(file_path, O_CREAT | O_EXCL | O_RDWR, 0666);
    if (fd == -1) {
      if (errno != EEXIST) {
        throw MmapException(
            "[Mmap::mmap] open file '" + std::string(file_path) + "' error", 
            errno);
      } else {
        // 文件已存在，打开它
        fd = ::open(file_path, O_CREAT | O_RDWR, 0666);
        if (fd == -1) {
          throw MmapException(
              "[Mmap::mmap] open file '" + std::string(file_path) + "' error", 
              errno);
        }
        is_create_ = false;
      }
    } else {
      // 文件是新创建的
      is_create_ = true;
    }

    // 设置文件大小
    ::lseek(fd, length - 1, SEEK_SET);
    ::write(fd, "\0", 1);

    // 执行内存映射
    addr_ = ::mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (addr_ == reinterpret_cast<void*>(-1)) {
      addr_ = nullptr;
      ::close(fd);
      throw MmapException(
          "[Mmap::mmap] mmap file '" + std::string(file_path) + "' error", 
          errno);
    }
    
    length_ = length;
    if (fd != -1) {
      ::close(fd);
    }
  }

  /**
   * @brief 解除内存映射
   * @throw MmapException 如果munmap失败
   * @note 析构函数会自动调用
   */
  void munmap() {
    if (addr_ == nullptr) {
      return;
    }

    int ret = ::munmap(addr_, length_);
    if (ret == -1) {
      throw MmapException("[Mmap::munmap] munmap error", errno);
    }

    addr_ = nullptr;
    length_ = 0;
    is_create_ = false;
  }

  /**
   * @brief 将内存修改同步到磁盘
   * @param is_sync true表示同步刷新，false表示异步刷新，默认false
   * @throw MmapException 如果msync失败
   * @note 同步刷新会阻塞直到完成，异步刷新立即返回
   */
  void msync(bool is_sync = false) {
    int ret = 0;
    if (is_sync) {
      ret = ::msync(addr_, length_, MS_SYNC | MS_INVALIDATE);
    } else {
      ret = ::msync(addr_, length_, MS_ASYNC | MS_INVALIDATE);
    }
    if (ret != 0) {
      throw MmapException("[Mmap::msync] msync error", errno);
    }
  }

  /**
   * @brief 获取映射内存的指针
   * @return 内存指针
   */
  void* GetPointer() const { return addr_; }

  /**
   * @brief 获取映射内存的大小
   * @return 内存大小（字节）
   */
  size_t GetSize() const { return length_; }

  /**
   * @brief 判断文件是否是新创建的
   * @return true表示文件是新创建的
   */
  bool IsCreate() const { return is_create_; }

  /**
   * @brief 设置是否拥有映射内存的所有权
   * @param is_owner true表示拥有所有权
   * @note 设置false可以转移所有权，析构时不会解映射
   */
  void SetOwner(bool is_owner) { is_owner_ = is_owner; }

private:
  bool is_owner_;    // 是否拥有映射内存的所有权
  void* addr_;       // 映射内存的地址
  size_t length_;    // 映射内存的大小
  bool is_create_;   // 文件是否是新创建的
};

// Compatibility aliases for legacy code
using Q_MMap = Mmap;
using Q_Mmap = Mmap;

}  // namespace tinylib

#endif  // TINYLIB_MMAP_H
