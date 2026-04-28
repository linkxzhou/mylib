// Copyright (c) 2025 tinylib
//
// tc_clientsocket.cpp - Client socket implementation (portable: Linux + macOS)
//
// Uses poll(2) instead of epoll(7) so the file compiles on both platforms.

#include "tinylib_clientsocket.h"

#include <cerrno>
#include <cstring>
#include <sstream>

// poll(2) is POSIX and works on both Linux and macOS
#include <poll.h>

namespace tinylib {

// ---- helpers -------------------------------------------------------------------

namespace {

// Returns int(SocketError) value, ready to return from a method.
constexpr int kSuccess  = static_cast<int>(SocketError::kSuccess);
constexpr int kSend     = static_cast<int>(SocketError::kSend);
constexpr int kSelect   = static_cast<int>(SocketError::kSelect);
constexpr int kTimeout  = static_cast<int>(SocketError::kTimeout);
constexpr int kRecv     = static_cast<int>(SocketError::kRecv);
constexpr int kClose    = static_cast<int>(SocketError::kClose);
constexpr int kConnect  = static_cast<int>(SocketError::kConnect);
constexpr int kSocket   = static_cast<int>(SocketError::kSocket);

/**
 * Wait for `fd` to be readable (events=POLLIN) or writable (events=POLLOUT).
 * @param timeout_ms  Milliseconds; 0 = infinite.
 * @return  >0 fd ready, 0 timed-out, <0 error.
 */
int PollFd(int fd, short events, int timeout_ms) {
  struct pollfd pfd;
  pfd.fd      = fd;
  pfd.events  = events;
  pfd.revents = 0;
  return poll(&pfd, 1, timeout_ms == 0 ? -1 : timeout_ms);
}

constexpr size_t kRecvBufSize = 8192;

}  // namespace

// ---- Endpoint ------------------------------------------------------------------

Endpoint::Endpoint() = default;

Endpoint::Endpoint(const std::string& host, int port, int timeout_ms,
                   bool is_tcp, int grid, int qos)
    : host_(host), port_(port), timeout_ms_(timeout_ms),
      is_tcp_(is_tcp), grid_(grid), qos_(qos) {}

Endpoint::Endpoint(const std::string& desc) {
  Parse(desc);
}

bool Endpoint::operator==(const Endpoint& o) const noexcept {
  return host_ == o.host_ && port_ == o.port_ &&
         timeout_ms_ == o.timeout_ms_ && is_tcp_ == o.is_tcp_ &&
         grid_ == o.grid_ && qos_ == o.qos_;
}

void Endpoint::Parse(const std::string& str) {
  grid_ = 0;
  qos_  = 0;

  const std::string delim = " \t\n\r";
  std::string::size_type beg, end = 0;

  // Parse protocol token (tcp|udp)
  beg = str.find_first_not_of(delim, end);
  if (beg == std::string::npos) {
    throw EndpointParseException("Endpoint::Parse error: " + str);
  }
  end = str.find_first_of(delim, beg);
  if (end == std::string::npos) end = str.size();

  std::string proto = str.substr(beg, end - beg);
  if (proto == "tcp") {
    is_tcp_ = true;
  } else if (proto == "udp") {
    is_tcp_ = false;
  } else {
    throw EndpointParseException(
        "Endpoint::Parse: expected tcp|udp, got '" + proto + "'");
  }

  // Parse -h -p -t -g -q options
  std::string rest = str.substr(end);
  end = 0;
  while (true) {
    beg = rest.find_first_not_of(delim, end);
    if (beg == std::string::npos) break;

    end = rest.find_first_of(delim, beg);
    if (end == std::string::npos) end = rest.size();

    std::string option = rest.substr(beg, end - beg);
    if (option.size() != 2 || option[0] != '-') {
      throw EndpointParseException("Endpoint::Parse bad option: " + str);
    }

    // Read argument (next non-option token)
    std::string arg;
    std::string::size_type abeg = rest.find_first_not_of(delim, end);
    if (abeg != std::string::npos && rest[abeg] != '-') {
      beg = abeg;
      end = rest.find_first_of(delim, beg);
      if (end == std::string::npos) end = rest.size();
      arg = rest.substr(beg, end - beg);
    }

    switch (option[1]) {
      case 'h': {
        if (arg.empty()) {
          throw EndpointParseException("Endpoint::Parse missing -h arg: " + str);
        }
        host_ = arg;
        break;
      }
      case 'p': {
        std::istringstream ss(arg);
        if (!(ss >> port_) || !ss.eof() || port_ < 0 || port_ > 65535) {
          throw EndpointParseException("Endpoint::Parse bad -p: " + str);
        }
        break;
      }
      case 't': {
        std::istringstream ss(arg);
        if (!(ss >> timeout_ms_) || !ss.eof()) {
          throw EndpointParseException("Endpoint::Parse bad -t: " + str);
        }
        break;
      }
      case 'g': {
        std::istringstream ss(arg);
        if (!(ss >> grid_) || !ss.eof()) {
          throw EndpointParseException("Endpoint::Parse bad -g: " + str);
        }
        break;
      }
      case 'q': {
        std::istringstream ss(arg);
        if (!(ss >> qos_) || !ss.eof()) {
          throw EndpointParseException("Endpoint::Parse bad -q: " + str);
        }
        break;
      }
      default:
        break;  // unknown option: silently ignore
    }
  }

  if (host_.empty()) {
    throw EndpointParseException("Endpoint::Parse: host must not be empty");
  }
  if (host_ == "*") {
    host_ = "0.0.0.0";
  }
}

std::string Endpoint::ToString() const {
  std::ostringstream os;
  os << (is_tcp_ ? "tcp" : "udp")
     << " -h " << host_
     << " -p " << port_
     << " -t " << timeout_ms_;
  if (grid_ != 0) os << " -g " << grid_;
  if (qos_  != 0) os << " -q " << qos_;
  return os.str();
}

// ---- ClientSocket (base) -------------------------------------------------------

ClientSocket::ClientSocket() = default;

ClientSocket::ClientSocket(const std::string& ip, int port, int timeout_ms)
    : ip_(ip), port_(port), timeout_ms_(timeout_ms) {}

void ClientSocket::Init(const std::string& ip, int port, int timeout_ms) {
  socket_.Close();
  ip_         = ip;
  port_       = port;
  timeout_ms_ = timeout_ms;
}

// ---- TcpClient -----------------------------------------------------------------

TcpClient::TcpClient(const std::string& ip, int port, int timeout_ms)
    : ClientSocket(ip, port, timeout_ms) {}

int TcpClient::CheckSocket() {
  if (socket_.IsValid()) {
    return kSuccess;
  }

  try {
    if (port_ == 0) {
      socket_.CreateSocket(SOCK_STREAM, AF_UNIX);
    } else {
      socket_.CreateSocket(SOCK_STREAM, AF_INET);
    }
    socket_.SetBlock(false);

    try {
      if (port_ == 0) {
        socket_.Connect(ip_.c_str());
      } else {
        socket_.Connect(ip_, port_);
      }
    } catch (const SocketConnectException&) {
      if (errno != EINPROGRESS) {
        socket_.Close();
        return kConnect;
      }
    }

    if (errno != EINPROGRESS) {
      socket_.Close();
      return kConnect;
    }

    int r = PollFd(socket_.GetFd(), POLLOUT, timeout_ms_);
    if (r < 0) {
      socket_.Close();
      return kSelect;
    } else if (r == 0) {
      socket_.Close();
      return kTimeout;
    }

    // Confirm connection success via getsockopt
    int err = 0;
    socklen_t len = sizeof(err);
    getsockopt(socket_.GetFd(), SOL_SOCKET, SO_ERROR, &err, &len);
    if (err != 0) {
      socket_.Close();
      return kConnect;
    }

    socket_.SetBlock(true);
  } catch (const SocketException&) {
    socket_.Close();
    return kSocket;
  }
  return kSuccess;
}

int TcpClient::Send(const char* buf, size_t len) {
  int r = CheckSocket();
  if (r != kSuccess) return r;

  if (socket_.Send(buf, len) < 0) {
    socket_.Close();
    return kSend;
  }
  return kSuccess;
}

int TcpClient::Recv(char* buf, size_t& len) {
  int r = CheckSocket();
  if (r != kSuccess) return r;

  int p = PollFd(socket_.GetFd(), POLLIN, timeout_ms_);
  if (p < 0) { socket_.Close(); return kSelect; }
  if (p == 0) { socket_.Close(); return kTimeout; }

  int n = socket_.Recv(static_cast<void*>(buf), len);
  if (n < 0) { socket_.Close(); return kRecv; }
  if (n == 0) { socket_.Close(); return kClose; }
  len = static_cast<size_t>(n);
  return kSuccess;
}

int TcpClient::RecvBySep(std::string& out, const std::string& sep) {
  out.clear();
  int r = CheckSocket();
  if (r != kSuccess) return r;

  char buf[kRecvBufSize];
  while (true) {
    int p = PollFd(socket_.GetFd(), POLLIN, timeout_ms_);
    if (p < 0) { socket_.Close(); return kSelect; }
    if (p == 0) { socket_.Close(); return kTimeout; }

    int n = socket_.Recv(static_cast<void*>(buf), sizeof(buf));
    if (n < 0) { socket_.Close(); return kRecv; }
    if (n == 0) { socket_.Close(); return kClose; }
    out.append(buf, static_cast<size_t>(n));

    if (out.size() >= sep.size() &&
        out.compare(out.size() - sep.size(), sep.size(), sep) == 0) {
      break;
    }
  }
  return kSuccess;
}

int TcpClient::RecvAll(std::string& out) {
  out.clear();
  int r = CheckSocket();
  if (r != kSuccess) return r;

  char buf[kRecvBufSize];
  while (true) {
    int p = PollFd(socket_.GetFd(), POLLIN, timeout_ms_);
    if (p < 0) { socket_.Close(); return kSelect; }
    if (p == 0) { socket_.Close(); return kTimeout; }

    int n = socket_.Recv(static_cast<void*>(buf), sizeof(buf));
    if (n < 0) { socket_.Close(); return kRecv; }
    if (n == 0) { break; }  // peer closed: success
    out.append(buf, static_cast<size_t>(n));
  }
  return kSuccess;
}

int TcpClient::RecvLength(char* buf, size_t len) {
  int r = CheckSocket();
  if (r != kSuccess) return r;

  size_t left = len, received = 0;
  while (left > 0) {
    int p = PollFd(socket_.GetFd(), POLLIN, timeout_ms_);
    if (p < 0) { socket_.Close(); return kSelect; }
    if (p == 0) { socket_.Close(); return kTimeout; }

    int n = socket_.Recv(static_cast<void*>(buf + received), left);
    if (n < 0) { socket_.Close(); return kRecv; }
    if (n == 0) { socket_.Close(); return kClose; }
    left     -= static_cast<size_t>(n);
    received += static_cast<size_t>(n);
  }
  return kSuccess;
}

int TcpClient::SendRecv(const char* sbuf, size_t slen,
                        char* rbuf, size_t& rlen) {
  int r = Send(sbuf, slen);
  if (r != kSuccess) return r;
  return Recv(rbuf, rlen);
}

int TcpClient::SendRecvBySep(const char* sbuf, size_t slen,
                              std::string& out, const std::string& sep) {
  int r = Send(sbuf, slen);
  if (r != kSuccess) return r;
  return RecvBySep(out, sep);
}

int TcpClient::SendRecvLine(const char* sbuf, size_t slen, std::string& out) {
  return SendRecvBySep(sbuf, slen, out, "\r\n");
}

int TcpClient::SendRecvAll(const char* sbuf, size_t slen, std::string& out) {
  int r = Send(sbuf, slen);
  if (r != kSuccess) return r;
  return RecvAll(out);
}

// ---- UdpClient -----------------------------------------------------------------

UdpClient::UdpClient(const std::string& ip, int port, int timeout_ms)
    : ClientSocket(ip, port, timeout_ms) {}

int UdpClient::CheckSocket() {
  if (socket_.IsValid()) return kSuccess;

  try {
    if (port_ == 0) {
      socket_.CreateSocket(SOCK_DGRAM, AF_UNIX);
      socket_.Bind(ip_.c_str());
    } else {
      socket_.CreateSocket(SOCK_DGRAM, AF_INET);
    }
    socket_.Connect(ip_, port_);
  } catch (const SocketConnectException&) {
    socket_.Close();
    return kConnect;
  } catch (const SocketException&) {
    socket_.Close();
    return kSocket;
  }
  return kSuccess;
}

int UdpClient::Send(const char* buf, size_t len) {
  int r = CheckSocket();
  if (r != kSuccess) return r;
  if (socket_.Send(buf, len) < 0) return kSend;
  return kSuccess;
}

int UdpClient::Recv(char* buf, size_t& len) {
  std::string ip;
  uint16_t port = 0;
  return Recv(buf, len, ip, port);
}

int UdpClient::Recv(char* buf, size_t& len,
                    std::string& remote_ip, uint16_t& remote_port) {
  int r = CheckSocket();
  if (r != kSuccess) return r;

  int p = PollFd(socket_.GetFd(), POLLIN, timeout_ms_);
  if (p < 0) return kSelect;
  if (p == 0) return kTimeout;

  int n = socket_.RecvFrom(buf, len, remote_ip, remote_port);
  if (n < 0) return kRecv;
  len = static_cast<size_t>(n);
  return kSuccess;
}

int UdpClient::SendRecv(const char* sbuf, size_t slen,
                        char* rbuf, size_t& rlen) {
  int r = Send(sbuf, slen);
  if (r != kSuccess) return r;
  return Recv(rbuf, rlen);
}

int UdpClient::SendRecv(const char* sbuf, size_t slen,
                        char* rbuf, size_t& rlen,
                        std::string& remote_ip, uint16_t& remote_port) {
  int r = Send(sbuf, slen);
  if (r != kSuccess) return r;
  return Recv(rbuf, rlen, remote_ip, remote_port);
}

}  // namespace tinylib
