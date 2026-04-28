#pragma once

// Copyright (c) 2025 tinylib
//
// tc_clientsocket.h - Client socket abstraction (TCP/UDP)
//
// Thread safety: NOT thread-safe. Do not share a single instance
// across threads without external synchronization.
//
// Platform: Linux + macOS (no epoll; uses poll(2) for portability).

#include "tinylib_exception.h"
#include "tinylib_socket.h"

#include <cstdint>
#include <sstream>
#include <string>

namespace tinylib {

// ---- Exceptions ----------------------------------------------------------------

/**
 * @brief Exception thrown when an Endpoint string cannot be parsed.
 */
struct EndpointParseException : public Exception {
  explicit EndpointParseException(const std::string& msg) : Exception(msg) {}
  ~EndpointParseException() noexcept override = default;
};

// ---- Endpoint ------------------------------------------------------------------

/**
 * @brief Represents a network endpoint (host + port + protocol + timeout).
 *
 * Supported string format:
 *   tcp -h 127.0.0.1 -p 2345 -t 10000
 *   udp -h 127.0.0.1 -p 2345 -t 10000
 *   tcp -h /tmp/sock.sock -p 0 -t 10000   (Unix-domain socket when port == 0)
 *
 * Thread safety: Thread-compatible (safe on distinct instances).
 */
class Endpoint {
 public:
  Endpoint();
  Endpoint(const std::string& host, int port, int timeout_ms,
           bool is_tcp = true, int grid = 0, int qos = 0);
  explicit Endpoint(const std::string& desc);

  Endpoint(const Endpoint&) = default;
  Endpoint& operator=(const Endpoint&) = default;
  Endpoint(Endpoint&&) noexcept = default;
  Endpoint& operator=(Endpoint&&) noexcept = default;
  ~Endpoint() = default;

  bool operator==(const Endpoint& other) const noexcept;

  const std::string& GetHost()    const noexcept { return host_; }
  int                GetPort()    const noexcept { return port_; }
  int                GetTimeout() const noexcept { return timeout_ms_; }
  bool               IsTcp()      const noexcept { return is_tcp_; }
  int                GetGrid()    const noexcept { return grid_; }
  int                GetQos()     const noexcept { return qos_; }
  bool               IsUnixLocal()const noexcept { return port_ == 0; }

  void SetHost(const std::string& h) { host_ = h; }
  void SetPort(int p)                { port_ = p; }
  void SetTimeout(int t)             { timeout_ms_ = t; }
  void SetTcp(bool b)                { is_tcp_ = b; }
  void SetGrid(int g)                { grid_ = g; }
  void SetQos(int q)                 { qos_ = q; }

  /**
   * @brief Parse an endpoint descriptor string into this object.
   * @throws EndpointParseException on invalid format.
   */
  void Parse(const std::string& desc);

  /** @brief Serialize back to descriptor string. */
  std::string ToString() const;

 private:
  std::string host_       = "0.0.0.0";
  int         port_       = 0;
  int         timeout_ms_ = 3000;
  bool        is_tcp_     = true;
  int         grid_       = 0;
  int         qos_        = 0;
};

// ---- Error codes ---------------------------------------------------------------

enum class SocketError : int {
  kSuccess         =  0,
  kSend            = -1,
  kSelect          = -2,
  kTimeout         = -3,
  kRecv            = -4,
  kClose           = -5,
  kConnect         = -6,
  kSocket          = -7,
};

// ---- ClientSocket (base) -------------------------------------------------------

/**
 * @brief Abstract base for synchronous client sockets.
 *
 * Thread safety: NOT thread-safe. Caller must serialize send/recv.
 */
class ClientSocket {
 public:
  ClientSocket();
  ClientSocket(const std::string& ip, int port, int timeout_ms);

  ClientSocket(const ClientSocket&) = delete;
  ClientSocket& operator=(const ClientSocket&) = delete;

  virtual ~ClientSocket() = default;

  void Init(const std::string& ip, int port, int timeout_ms);

  virtual int Send(const char* buf, size_t len) = 0;
  virtual int Recv(char* buf, size_t& len)       = 0;

 protected:
  Socket  socket_;
  std::string ip_;
  int         port_       = 0;
  int         timeout_ms_ = 3000;
};

// ---- TcpClient -----------------------------------------------------------------

/**
 * @brief Synchronous TCP client socket.
 *
 * Connects lazily on first Send/Recv. Re-opens on next call after any error.
 *
 * Thread safety: NOT thread-safe.
 */
class TcpClient : public ClientSocket {
 public:
  TcpClient() = default;
  TcpClient(const std::string& ip, int port, int timeout_ms);

  TcpClient(const TcpClient&) = delete;
  TcpClient& operator=(const TcpClient&) = delete;

  ~TcpClient() override = default;

  int Send(const char* buf, size_t len) override;
  int Recv(char* buf, size_t& len) override;

  /** Recv until separator string is found (separator included in output). */
  int RecvBySep(std::string& out, const std::string& sep);

  /** Recv until peer closes the connection. */
  int RecvAll(std::string& out);

  /** Recv exactly `len` bytes. */
  int RecvLength(char* buf, size_t len);

  int SendRecv(const char* sbuf, size_t slen, char* rbuf, size_t& rlen);
  int SendRecvBySep(const char* sbuf, size_t slen, std::string& out,
                    const std::string& sep);
  int SendRecvLine(const char* sbuf, size_t slen, std::string& out);
  int SendRecvAll(const char* sbuf, size_t slen, std::string& out);

 private:
  /** Ensure socket is open and connected. Returns SocketError as int. */
  int CheckSocket();
};

// ---- UdpClient -----------------------------------------------------------------

/**
 * @brief Synchronous UDP client socket.
 *
 * Thread safety: NOT thread-safe.
 */
class UdpClient : public ClientSocket {
 public:
  UdpClient() = default;
  UdpClient(const std::string& ip, int port, int timeout_ms);

  UdpClient(const UdpClient&) = delete;
  UdpClient& operator=(const UdpClient&) = delete;

  ~UdpClient() override = default;

  int Send(const char* buf, size_t len) override;
  int Recv(char* buf, size_t& len) override;
  int Recv(char* buf, size_t& len, std::string& remote_ip,
           uint16_t& remote_port);

  int SendRecv(const char* sbuf, size_t slen, char* rbuf, size_t& rlen);
  int SendRecv(const char* sbuf, size_t slen, char* rbuf, size_t& rlen,
               std::string& remote_ip, uint16_t& remote_port);

 private:
  int CheckSocket();
};

// ---- Backward-compatibility aliases --------------------------------------------
using TCPClient            = TcpClient;
using UDPClient            = UdpClient;

}  // namespace tinylib
