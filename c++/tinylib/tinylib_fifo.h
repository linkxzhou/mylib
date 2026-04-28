#ifndef TINYLIB_TC_FIFO_H
#define TINYLIB_TC_FIFO_H

#include <string>

namespace tinylib {

// Copyright (c) 2025 tinylib
// 
// 文件功能：
// 本文件提供了FIFO（命名管道）的封装类。
// 支持创建、打开、读写FIFO管道操作。
//
// 主要功能：
// 1. FIFO管道的创建和打开
// 2. 支持读写模式设置
// 3. 提供读写操作接口
// 4. 自动管理文件描述符
// 5. 支持权限设置
//
// 使用注意事项：
// 1. FIFO是阻塞式操作，读写可能会阻塞
// 2. 需要确保读写端都已打开才能正常工作
// 3. 支持所有者模式，可以控制是否自动删除FIFO文件
// 4. 线程不安全，多线程环境需要外部同步
// 5. 适用于进程间通信

/**
 * @brief FIFO管道操作类
 * 
 * 提供FIFO（命名管道）的创建、打开、读写等操作。
 * 支持进程间通信。
 */
class Fifo {
 public:
  /**
   * @brief 管道读写模式枚举
   * 
   * 定义了对管道的操作类型。
   */
  enum RwMode { 
    kWrite = 1,  // 写管道
    kRead = 2    // 读管道
  };

  /**
   * @brief 构造函数
   * @param owner 是否拥有管道，默认为true
   */
  explicit Fifo(bool owner = true);

  /**
   * @brief 析构函数
   */
  ~Fifo();

  /**
   * @brief 打开FIFO
   * @param path 要打开的FIFO文件路径
   * @param rw_mode 管道读写模式
   * @param mode 创建FIFO文件的权限，默认为可读可写
   * @return 0表示成功，-1表示失败
   */
  int Open(const std::string& path, RwMode rw_mode, mode_t mode = 0777);

  /**
   * @brief 关闭FIFO
   */
  void Close();

  /**
   * @brief 获取FIFO的文件描述符
   * @return FIFO的文件描述符
   */
  int GetFd() const { return fd_; }

  /**
   * @brief 从管道读取数据
   * 
   * 读取成功时返回实际读取的字节数，返回值为0表示已经到达文件的结尾，小于0表示出现了错误。
   * 
   * @param buffer 读取缓冲区
   * @param max_size 读取数据的大小
   * @return 读取的数据长度，小于0表示失败
   */
  int Read(char* buffer, size_t max_size);

  /**
   * @brief 向管道写入数据
   * @param buffer 要写入的数据
   * @param buffer_len 数据的大小
   * @return 大于0表示写了部分或者全部数据，小于0表示出现错误
   */
  int Write(const char* buffer, size_t buffer_len);

private:
  std::string path_name_;  // FIFO文件的路径
  bool owner_;             // 是否拥有FIFO
  RwMode rw_mode_;         // FIFO的文件的操作类型
  int fd_;                 // FIFO的文件描述符
};

// Compatibility aliases for legacy code
using Q_Fifo = Fifo;

}  // namespace tinylib

#endif  // TINYLIB_TC_FIFO_H
