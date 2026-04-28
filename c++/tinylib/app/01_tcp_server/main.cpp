// 多线程 TCP 服务器最小示例：基于 tinylib::Socket 的 Echo Server
// 约束：仅使用 tinylib 提供的库和 C++ 标准库，不引入额外第三方依赖。
// 
// 用法（示例）：
//   g++ -std=c++11 -I. app/01_tcp_server/main.cpp tinylib_socket.cpp \
//       -o app_tcp_server
//   ./app_tcp_server 127.0.0.1 12345
// 然后用 telnet / nc 连接到 127.0.0.1:12345，输入一行回车即可收到原样回显。
//
// 注意：当前实现仅为教学/演示用途：
//   - 单线程 accept + 单线程处理连接，未使用 ThreadPool
//   - 每个连接简单读一行（遇到 '\n' 结束）并回显
//   - 没有实现优雅退出、日志系统、错误码细化

#include "tinylib_exception.h"
#include "tinylib_socket.h"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

int EchoOnce(tinylib::Socket& client) {
  std::string peer_addr;
  uint16_t peer_port = 0;
  try {
    client.GetPeerName(peer_addr, peer_port);
  } catch (...) {
    peer_addr = "?";
    peer_port = 0;
  }

  char buf[1024];
  int pos = 0;

  while (pos < static_cast<int>(sizeof(buf)) - 1) {
    int ret = client.Recv(buf + pos, 1, 0);
    if (ret <= 0) {
      return -1;  // 对端关闭或出错
    }
    if (buf[pos] == '\n') {
      ++pos;
      break;
    }
    ++pos;
  }

  buf[pos] = '\0';

  std::cout << "[server] recv from " << peer_addr << ":" << peer_port
            << " => " << buf;

  int len = pos;
  int sent = 0;
  while (sent < len) {
    int ret = client.Send(buf + sent, len - sent, 0);
    if (ret <= 0) {
      return -1;
    }
    sent += ret;
  }

  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "Usage: " << argv[0] << " <bind_ip> <port>\n";
    return 1;
  }

  const std::string bind_ip = argv[1];
  const int port = std::atoi(argv[2]);

  try {
    tinylib::Socket listen_sock;
    listen_sock.CreateSocket(SOCK_STREAM, AF_INET);

    int reuse = 1;
    listen_sock.SetSockOpt(SO_REUSEADDR, &reuse, sizeof(reuse));

    listen_sock.Bind(bind_ip, port);
    listen_sock.Listen(128);

    std::string sock_addr;
    uint16_t sock_port = 0;
    listen_sock.GetSockName(sock_addr, sock_port);
    std::cout << "[server] listening on " << sock_addr << ":" << sock_port
              << " ...\n";

    while (true) {
      tinylib::Socket client_sock;
      struct sockaddr_in addr;
      socklen_t len = sizeof(addr);
      int fd = listen_sock.Accept(
          client_sock, reinterpret_cast<struct sockaddr*>(&addr), len);
      if (fd < 0) {
        continue;
      }

      EchoOnce(client_sock);

      client_sock.Close();
    }

  } catch (const tinylib::Exception& ex) {
    std::cerr << "[server] exception: " << ex.what() << " (" << ex.GetErrorCode()
              << ")\n";
    return 2;
  } catch (const std::exception& ex) {
    std::cerr << "[server] std::exception: " << ex.what() << "\n";
    return 3;
  } catch (...) {
    std::cerr << "[server] unknown exception\n";
    return 4;
  }

  return 0;
}
