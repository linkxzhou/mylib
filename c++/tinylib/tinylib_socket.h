#ifndef TINYLIB_TC_SOCKET_H
#define TINYLIB_TC_SOCKET_H

// Copyright (c) 2025 tinylib
// 
// 文件功能：
// 本文件提供了Socket网络编程的封装类，包括客户端和服务端的Socket操作。
// 支持TCP/UDP协议、Unix域套接字，提供了完整的网络通信接口。
//
// 主要功能：
// 1. Socket的创建、绑定、监听、连接、接受连接
// 2. 数据的发送和接收（TCP/UDP）
// 3. Socket选项的设置和获取
// 4. 阻塞/非阻塞模式设置
// 5. 本地主机地址获取
// 6. 管道创建
//
// 使用注意事项：
// 1. 默认情况下，Socket对象拥有文件描述符，析构时会自动关闭
// 2. 可以通过setOwner设置是否拥有文件描述符
// 3. 支持IPv4、IPv6和Unix域套接字
// 4. 异常安全，操作失败会抛出SocketException
// 5. 提供了NoThrow版本的连接函数，不抛出异常
// 6. 禁止拷贝和赋值，防止文件描述符泄漏

#include "tinylib_exception.h"
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <vector>

namespace tinylib {

/**
 * @brief Socket异常类
 * 
 * 用于Socket操作失败时抛出异常。
 */
struct SocketException : public Exception {
  explicit SocketException(const std::string& buffer) : Exception(buffer) {}
  SocketException(const std::string& buffer, int err) : Exception(buffer, err) {}
  ~SocketException() throw() {}
};

/**
 * @brief Socket连接异常类
 * 
 * 用于Socket连接失败时抛出异常。
 */
struct SocketConnectException : public SocketException {
  explicit SocketConnectException(const std::string& buffer)
      : SocketException(buffer) {}
  SocketConnectException(const std::string& buffer, int err)
      : SocketException(buffer, err) {}
  ~SocketConnectException() throw() {}
};

/**
 * @brief Socket封装类
 * 
 * 提供了完整的Socket网络编程接口，支持TCP/UDP协议。
 * 封装了底层的socket API，提供了更加安全和易用的接口。
 */
class Socket {
public:
  // 默认构造函数
  Socket();

  // 虚析构函数，自动关闭套接字
  virtual ~Socket();

  /**
   * @brief 初始化Socket对象
   * @param fd 文件描述符
   * @param owner 是否拥有文件描述符（拥有者析构时会关闭）
   * @param domain 地址族（AF_INET/AF_INET6/AF_UNIX）
   */
  void Init(int fd, bool owner, int domain = AF_INET);

  /**
   * @brief 设置是否拥有文件描述符
   * @param owner true表示拥有，析构时会关闭
   */
  void SetOwner(bool owner) { owner_ = owner; }

  /**
   * @brief 设置地址族
   * @param domain 地址族（AF_INET/AF_INET6/AF_UNIX）
   */
  void SetDomain(int domain) { domain_ = domain; }

  /**
   * @brief 创建Socket
   * @param socket_type Socket类型（SOCK_STREAM/SOCK_DGRAM）
   * @param domain 地址族（AF_INET/AF_INET6/AF_UNIX）
   */
  void CreateSocket(int socket_type = SOCK_STREAM, int domain = AF_INET);

  /**
   * @brief 获取文件描述符
   * @return Socket文件描述符
   */
  int GetFd() const { return sock_; }

  /**
   * @brief 判断Socket是否有效
   * @return true表示Socket有效
   */
  bool IsValid() const { return sock_ != kInvalidSocket; }

  /**
   * @brief 关闭Socket
   */
  void Close();

  /**
   * @brief 获取对端地址和端口（TCP/UDP）
   * @param peer_address 输出对端地址
   * @param peer_port 输出对端端口
   */
  void GetPeerName(std::string& peer_address, uint16_t& peer_port);

  /**
   * @brief 获取对端路径名（Unix域套接字）
   * @param path_name 输出对端路径名
   */
  void GetPeerName(std::string& path_name);

  /**
   * @brief 获取本地地址和端口（TCP/UDP）
   * @param sock_address 输出本地地址
   * @param sock_port 输出本地端口
   */
  void GetSockName(std::string& sock_address, uint16_t& sock_port);

  /**
   * @brief 获取本地路径名（Unix域套接字）
   * @param path_name 输出本地路径名
   */
  void GetSockName(std::string& path_name);

  /**
   * @brief 设置Socket选项
   * @param opt 选项名
   * @param opt_val 选项值指针
   * @param opt_len 选项值长度
   * @param level 协议层次（默认SOL_SOCKET）
   * @return 0表示成功，-1表示失败
   */
  int SetSockOpt(int opt, const void* opt_val, socklen_t opt_len,
                 int level = SOL_SOCKET);

  /**
   * @brief 获取Socket选项
   * @param opt 选项名
   * @param opt_val 输出选项值指针
   * @param opt_len 输入输出选项值长度
   * @param level 协议层次（默认SOL_SOCKET）
   * @return 0表示成功，-1表示失败
   */
  int GetSockOpt(int opt, void* opt_val, socklen_t& opt_len,
                 int level = SOL_SOCKET);

  /**
   * @brief 接受客户端连接
   * @param sock 输出客户端Socket对象
   * @param sock_addr 输出客户端地址结构
   * @param sock_len 输入输出地址结构长度
   * @return 客户端文件描述符
   */
  int Accept(Socket& sock, struct sockaddr* sock_addr, socklen_t& sock_len);

  /**
   * @brief 绑定IP地址和端口
   * @param server_addr 服务器地址
   * @param port 端口号
   */
  void Bind(const std::string& server_addr, int port);

  /**
   * @brief 绑定Unix域套接字路径
   * @param path_name Unix域套接字路径
   */
  void Bind(const char* path_name);

  /**
   * @brief 连接到服务器（TCP）
   * @param server_addr 服务器地址
   * @param port 端口号
   * @throws SocketConnectException 连接失败时抛出
   */
  void Connect(const std::string& server_addr, uint16_t port);

  /**
   * @brief 连接到Unix域套接字
   * @param path_name Unix域套接字路径
   * @throws SocketConnectException 连接失败时抛出
   */
  void Connect(const char* path_name);

  /**
   * @brief 连接到服务器（不抛出异常）
   * @param server_addr 服务器地址
   * @param port 端口号
   * @return 0表示成功，-1表示失败
   */
  int ConnectNoThrow(const std::string& server_addr, uint16_t port);

  /**
   * @brief 连接到指定地址（不抛出异常）
   * @param addr 地址结构指针
   * @return 0表示成功，-1表示失败
   */
  int ConnectNoThrow(struct sockaddr* addr);

  /**
   * @brief 连接到Unix域套接字（不抛出异常）
   * @param path_name Unix域套接字路径
   * @return 0表示成功，-1表示失败
   */
  int ConnectNoThrow(const char* path_name);

  /**
   * @brief 监听端口
   * @param conn_backlog 连接队列长度
   */
  void Listen(int conn_backlog);

  /**
   * @brief 接收数据（TCP）
   * @param buf 接收缓冲区
   * @param len 缓冲区长度
   * @param flag 接收标志
   * @return 实际接收的字节数
   */
  int Recv(void* buf, size_t len, int flag = 0);

  /**
   * @brief 发送数据（TCP）
   * @param buf 发送缓冲区
   * @param len 缓冲区长度
   * @param flag 发送标志
   * @return 实际发送的字节数
   */
  int Send(const void* buf, size_t len, int flag = 0);

  /**
   * @brief 接收数据（UDP）
   * @param buf 接收缓冲区
   * @param len 缓冲区长度
   * @param from_addr 输出发送端地址
   * @param from_port 输出发送端端口
   * @param flags 接收标志
   * @return 实际接收的字节数
   */
  int RecvFrom(void* buf, size_t len, std::string& from_addr, 
               uint16_t& from_port, int flags = 0);

  /**
   * @brief 接收数据（UDP）
   * @param buf 接收缓冲区
   * @param len 缓冲区长度
   * @param from_addr 输出发送端地址结构
   * @param from_len 输入输出地址结构长度
   * @param flags 接收标志
   * @return 实际接收的字节数
   */
  int RecvFrom(void* buf, size_t len, struct sockaddr* from_addr,
               socklen_t& from_len, int flags = 0);

  /**
   * @brief 发送数据（UDP）
   * @param buf 发送缓冲区
   * @param len 缓冲区长度
   * @param to_addr 目标地址
   * @param to_port 目标端口
   * @param flags 发送标志
   * @return 实际发送的字节数
   */
  int SendTo(const void* buf, size_t len, const std::string& to_addr,
             uint16_t to_port, int flags = 0);

  /**
   * @brief 发送数据（UDP）
   * @param buf 发送缓冲区
   * @param len 缓冲区长度
   * @param to_addr 目标地址结构
   * @param to_len 地址结构长度
   * @param flags 发送标志
   * @return 实际发送的字节数
   */
  int SendTo(const void* buf, size_t len, struct sockaddr* to_addr,
             socklen_t to_len, int flags = 0);

  /**
   * @brief 关闭连接的一部分
   * @param how 关闭方式（SHUT_RD/SHUT_WR/SHUT_RDWR）
   */
  void Shutdown(int how);

  /**
   * @brief 设置阻塞/非阻塞模式
   * @param block true表示阻塞模式，false表示非阻塞模式
   */
  void SetBlock(bool block = false);

  /**
   * @brief 设置不等待关闭（立即关闭）
   */
  void SetNoCloseWait();

  /**
   * @brief 设置关闭等待时间
   * @param delay 等待时间（秒）
   */
  void SetCloseWait(int delay = 30);

  /**
   * @brief 设置默认关闭等待模式
   */
  void SetCloseWaitDefault();

  /**
   * @brief 设置TCP_NODELAY选项（禁用Nagle算法）
   */
  void SetTcpNoDelay();

  /**
   * @brief 设置保持连接活动
   */
  void SetKeepAlive();

  /**
   * @brief 获取接收缓冲区大小
   * @return 缓冲区大小（字节）
   */
  int GetRecvBufferSize();

  /**
   * @brief 设置接收缓冲区大小
   * @param size 缓冲区大小（字节）
   */
  void SetRecvBufferSize(int size);

  /**
   * @brief 获取发送缓冲区大小
   * @return 缓冲区大小（字节）
   */
  int GetSendBufferSize();

  /**
   * @brief 设置发送缓冲区大小
   * @param size 缓冲区大小（字节）
   */
  void SetSendBufferSize(int size);

  /**
   * @brief 获取本地主机所有IP地址
   * @return IP地址列表
   */
  static std::vector<std::string> GetLocalHosts();

  /**
   * @brief 设置文件描述符的阻塞/非阻塞模式
   * @param fd 文件描述符
   * @param block true表示阻塞模式
   */
  static void SetBlock(int fd, bool block);

  /**
   * @brief 创建管道
   * @param fds 输出管道文件描述符数组[2]
   * @param block 是否设置为阻塞模式
   */
  static void CreatePipe(int fds[2], bool block);

  /**
   * @brief 解析IP地址字符串
   * @param addr 地址字符串
   * @param in_addr 输出地址结构
   */
  static void ParseAddr(const std::string& addr, struct in_addr& in_addr);

  /**
   * @brief 绑定地址结构
   * @param bind_addr 地址结构指针
   * @param addr_len 地址结构长度
   */
  void Bind(struct sockaddr* bind_addr, socklen_t addr_len);

protected:
  /**
   * @brief 连接到指定地址
   * @param server_addr 服务器地址结构
   * @param server_len 地址结构长度
   * @return 0表示成功，-1表示失败
   */
  int Connect(struct sockaddr* server_addr, socklen_t server_len);

  /**
   * @brief 获取对端地址结构
   * @param peer_addr 输出对端地址结构
   * @param peer_len 输入输出地址结构长度
   */
  void GetPeerName(struct sockaddr* peer_addr, socklen_t& peer_len);

  /**
   * @brief 获取本地地址结构
   * @param sock_addr 输出本地地址结构
   * @param sock_len 输入输出地址结构长度
   */
  void GetSockName(struct sockaddr* sock_addr, socklen_t& sock_len);

private:
  // 禁止拷贝和赋值
  Socket(const Socket& sock) = delete;
  Socket& operator=(const Socket& sock) = delete;

protected:
  static const int kInvalidSocket = -1;  // 无效Socket标记

  int sock_;       // Socket文件描述符
  bool owner_;     // 是否拥有文件描述符
  int domain_;     // 地址族
};

// Compatibility aliases for legacy code

} // namespace tinylib
#endif
