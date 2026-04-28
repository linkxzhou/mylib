#include <arpa/inet.h>
#include <cassert>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include "tinylib_common.h"
#include "tinylib_socket.h"

namespace tinylib {

Socket::Socket()
    : sock_(kInvalidSocket), owner_(true), domain_(AF_INET) {}

Socket::~Socket() {
  if (owner_) {
    Close();
  }
}

void Socket::Init(int fd, bool bOwner, int iDomain) {
  if (owner_) {
    Close();
  }

  sock_   = fd;
  owner_  = bOwner;
  domain_ = iDomain;
}

void Socket::CreateSocket(int iSocketType, int iDomain) {
  assert(iSocketType == SOCK_STREAM || iSocketType == SOCK_DGRAM);
  Close();

  domain_ = iDomain;
  sock_   = ::socket(iDomain, iSocketType, 0);

  if (sock_ < 0) {
    sock_ = kInvalidSocket;
    throw SocketException(
        "[Socket::CreateSocket] create socket error: " +
        std::string(strerror(errno)));
  }
}

void Socket::GetPeerName(std::string &peer_address, uint16_t &peer_port) {
  assert(domain_ == AF_INET);

  struct sockaddr stPeer;
  memset(&stPeer, 0, sizeof(stPeer));
  socklen_t iPeerLen = sizeof(stPeer);

  GetPeerName(&stPeer, iPeerLen);

  char sAddr[INET_ADDRSTRLEN] = "";
  struct sockaddr_in *p = reinterpret_cast<struct sockaddr_in *>(&stPeer);
  inet_ntop(domain_, &p->sin_addr, sAddr, sizeof(sAddr));

  peer_address = sAddr;
  peer_port    = ntohs(p->sin_port);
}

void Socket::GetPeerName(std::string &path_name) {
  assert(domain_ == AF_LOCAL);

  struct sockaddr_un stSock;
  memset(&stSock, 0, sizeof(stSock));
  socklen_t iSockLen = sizeof(stSock);
  GetPeerName(reinterpret_cast<struct sockaddr *>(&stSock), iSockLen);

  path_name = stSock.sun_path;
}

void Socket::GetPeerName(struct sockaddr *peer_addr, socklen_t &peer_len) {
  if (getpeername(sock_, peer_addr, &peer_len) < 0) {
    throw SocketException("[Socket::GetPeerName] getpeername error", errno);
  }
}

void Socket::GetSockName(std::string &sock_address, uint16_t &sock_port) {
  assert(domain_ == AF_INET);

  struct sockaddr stSock;
  memset(&stSock, 0, sizeof(stSock));
  socklen_t iSockLen = sizeof(stSock);

  GetSockName(&stSock, iSockLen);

  char sAddr[INET_ADDRSTRLEN] = "";
  struct sockaddr_in *p = reinterpret_cast<struct sockaddr_in *>(&stSock);
  inet_ntop(domain_, &p->sin_addr, sAddr, sizeof(sAddr));

  sock_address = sAddr;
  sock_port    = ntohs(p->sin_port);
}

void Socket::GetSockName(std::string &path_name) {
  assert(domain_ == AF_LOCAL);

  struct sockaddr_un stSock;
  memset(&stSock, 0, sizeof(stSock));
  socklen_t iSockLen = sizeof(stSock);
  GetSockName(reinterpret_cast<struct sockaddr *>(&stSock), iSockLen);

  path_name = stSock.sun_path;
}

void Socket::GetSockName(struct sockaddr *sock_addr, socklen_t &sock_len) {
  if (getsockname(sock_, sock_addr, &sock_len) < 0) {
    throw SocketException("[Socket::GetSockName] getsockname error", errno);
  }
}

int Socket::Accept(Socket &tcSock, struct sockaddr *pstSockAddr,
                   socklen_t &iSockLen) {
  assert(tcSock.sock_ == kInvalidSocket);

  int ifd;
  while ((ifd = ::accept(sock_, pstSockAddr, &iSockLen)) < 0 &&
         errno == EINTR)
    ;

  tcSock.sock_   = ifd;
  tcSock.domain_ = domain_;
  return tcSock.sock_;
}

// ParseAddr: resolves hostname or dotted-decimal to in_addr.
// Uses getaddrinfo(3) — POSIX, works on Linux and macOS.
void Socket::ParseAddr(const std::string &addr, struct in_addr &sin_addr) {
  // Fast path: dotted-decimal
  int iRet = inet_pton(AF_INET, addr.c_str(), &sin_addr);
  if (iRet > 0) {
    return;
  }
  if (iRet < 0) {
    throw SocketException("[Socket::ParseAddr] inet_pton error", errno);
  }

  // Hostname resolution via getaddrinfo (thread-safe, cross-platform)
  struct addrinfo hints;
  memset(&hints, 0, sizeof(hints));
  hints.ai_family   = AF_INET;
  hints.ai_socktype = SOCK_STREAM;

  struct addrinfo *res = nullptr;
  int err = getaddrinfo(addr.c_str(), nullptr, &hints, &res);
  if (err != 0 || res == nullptr) {
    throw SocketException(
        "[Socket::ParseAddr] getaddrinfo error for '" + addr +
        "': " + std::string(gai_strerror(err)));
  }

  sin_addr =
      reinterpret_cast<struct sockaddr_in *>(res->ai_addr)->sin_addr;
  freeaddrinfo(res);
}

void Socket::Bind(const std::string &sServerAddr, int port) {
  assert(domain_ == AF_INET);

  struct sockaddr_in stBindAddr;
  memset(&stBindAddr, 0, sizeof(stBindAddr));
  stBindAddr.sin_family = static_cast<sa_family_t>(domain_);
  stBindAddr.sin_port   = htons(static_cast<uint16_t>(port));

  if (sServerAddr.empty()) {
    stBindAddr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else {
    ParseAddr(sServerAddr, stBindAddr.sin_addr);
  }

  try {
    Bind(reinterpret_cast<struct sockaddr *>(&stBindAddr),
         sizeof(stBindAddr));
  } catch (...) {
    throw SocketException(
        "[Socket::Bind] bind '" + sServerAddr + ":" +
        Common::tostr(port) + "' error",
        errno);
  }
}

void Socket::Bind(const char *sPathName) {
  assert(domain_ == AF_LOCAL);

  unlink(sPathName);

  struct sockaddr_un stBindAddr;
  memset(&stBindAddr, 0, sizeof(stBindAddr));
  stBindAddr.sun_family = static_cast<sa_family_t>(domain_);
  strncpy(stBindAddr.sun_path, sPathName, sizeof(stBindAddr.sun_path) - 1);

  try {
    Bind(reinterpret_cast<struct sockaddr *>(&stBindAddr),
         sizeof(stBindAddr));
  } catch (...) {
    throw SocketException(
        "[Socket::Bind] bind '" + std::string(sPathName) + "' error", errno);
  }
}

void Socket::Bind(struct sockaddr *pstBindAddr, socklen_t iAddrLen) {
  // SO_REUSEADDR: avoid "address already in use" after restart
  int iReuseAddr = 1;
  SetSockOpt(SO_REUSEADDR, &iReuseAddr, sizeof(int), SOL_SOCKET);

  if (::bind(sock_, pstBindAddr, iAddrLen) < 0) {
    throw SocketException("[Socket::Bind] bind error", errno);
  }
}

void Socket::Close() {
  if (sock_ != kInvalidSocket) {
    ::close(sock_);
    sock_ = kInvalidSocket;
  }
}

int Socket::ConnectNoThrow(const std::string &sServerAddr, uint16_t port) {
  assert(domain_ == AF_INET);

  if (sServerAddr.empty()) {
    throw SocketException(
        "[Socket::ConnectNoThrow] server address is empty!");
  }

  struct sockaddr_in stServerAddr;
  memset(&stServerAddr, 0, sizeof(stServerAddr));
  stServerAddr.sin_family = static_cast<sa_family_t>(domain_);
  ParseAddr(sServerAddr, stServerAddr.sin_addr);
  stServerAddr.sin_port = htons(port);

  return Connect(reinterpret_cast<struct sockaddr *>(&stServerAddr),
                 sizeof(stServerAddr));
}

int Socket::ConnectNoThrow(struct sockaddr *addr) {
  assert(domain_ == AF_INET);
  return Connect(addr, sizeof(struct sockaddr));
}

void Socket::Connect(const std::string &sServerAddr, uint16_t port) {
  int ret = ConnectNoThrow(sServerAddr, port);
  if (ret < 0) {
    throw SocketConnectException("[Socket::Connect] connect error", errno);
  }
}

void Socket::Connect(const char *sPathName) {
  int ret = ConnectNoThrow(sPathName);
  if (ret < 0) {
    throw SocketConnectException("[Socket::Connect] connect error", errno);
  }
}

int Socket::ConnectNoThrow(const char *sPathName) {
  assert(domain_ == AF_LOCAL);

  struct sockaddr_un stServerAddr;
  memset(&stServerAddr, 0, sizeof(stServerAddr));
  stServerAddr.sun_family = static_cast<sa_family_t>(domain_);
  strncpy(stServerAddr.sun_path, sPathName,
          sizeof(stServerAddr.sun_path) - 1);

  return Connect(reinterpret_cast<struct sockaddr *>(&stServerAddr),
                 sizeof(stServerAddr));
}

int Socket::Connect(struct sockaddr *pstServerAddr, socklen_t serverLen) {
  return ::connect(sock_, pstServerAddr, serverLen);
}

void Socket::Listen(int iConnBackLog) {
  if (::listen(sock_, iConnBackLog) < 0) {
    throw SocketException("[Socket::Listen] listen error", errno);
  }
}

int Socket::Recv(void *pvBuf, size_t iLen, int iFlag) {
  return ::recv(sock_, pvBuf, iLen, iFlag);
}

int Socket::Send(const void *pvBuf, size_t iLen, int iFlag) {
  return ::send(sock_, pvBuf, iLen, iFlag);
}

int Socket::RecvFrom(void *pvBuf, size_t iLen, std::string &sFromAddr,
                     uint16_t &iFromPort, int iFlags) {
  struct sockaddr_in stFromAddr;
  socklen_t iFromLen = sizeof(stFromAddr);
  memset(&stFromAddr, 0, sizeof(stFromAddr));

  int iBytes = RecvFrom(pvBuf, iLen,
                        reinterpret_cast<struct sockaddr *>(&stFromAddr),
                        iFromLen, iFlags);
  if (iBytes >= 0) {
    char sAddr[INET_ADDRSTRLEN] = "";
    inet_ntop(AF_INET, &stFromAddr.sin_addr, sAddr, sizeof(sAddr));
    sFromAddr  = sAddr;
    iFromPort  = ntohs(stFromAddr.sin_port);
  }

  return iBytes;
}

int Socket::RecvFrom(void *pvBuf, size_t iLen,
                     struct sockaddr *pstFromAddr, socklen_t &iFromLen,
                     int iFlags) {
  return ::recvfrom(sock_, pvBuf, iLen, iFlags, pstFromAddr, &iFromLen);
}

int Socket::SendTo(const void *pvBuf, size_t iLen,
                   const std::string &sToAddr, uint16_t port, int iFlags) {
  struct sockaddr_in stToAddr;
  memset(&stToAddr, 0, sizeof(stToAddr));
  stToAddr.sin_family = static_cast<sa_family_t>(domain_);

  if (sToAddr.empty()) {
    stToAddr.sin_addr.s_addr = htonl(INADDR_BROADCAST);
  } else {
    ParseAddr(sToAddr, stToAddr.sin_addr);
  }
  stToAddr.sin_port = htons(port);

  return SendTo(pvBuf, iLen,
                reinterpret_cast<struct sockaddr *>(&stToAddr),
                sizeof(stToAddr), iFlags);
}

int Socket::SendTo(const void *pvBuf, size_t iLen,
                   struct sockaddr *pstToAddr, socklen_t iToLen,
                   int iFlags) {
  return ::sendto(sock_, pvBuf, iLen, iFlags, pstToAddr, iToLen);
}

void Socket::Shutdown(int iHow) {
  if (::shutdown(sock_, iHow) < 0) {
    throw SocketException("[Socket::Shutdown] shutdown error", errno);
  }
}

void Socket::SetBlock(bool bBlock) {
  assert(sock_ != kInvalidSocket);
  SetBlock(sock_, bBlock);
}

int Socket::SetSockOpt(int opt, const void *pvOptVal, socklen_t optLen,
                       int level) {
  return setsockopt(sock_, level, opt, pvOptVal, optLen);
}

int Socket::GetSockOpt(int opt, void *pvOptVal, socklen_t &optLen,
                       int level) {
  return getsockopt(sock_, level, opt, pvOptVal, &optLen);
}

void Socket::SetNoCloseWait() {
  linger stLinger;
  stLinger.l_onoff  = 1;
  stLinger.l_linger = 0;

  if (SetSockOpt(SO_LINGER, &stLinger, sizeof(linger), SOL_SOCKET) == -1) {
    throw SocketException("[Socket::SetNoCloseWait] error", errno);
  }
}

void Socket::SetCloseWait(int delay) {
  linger stLinger;
  stLinger.l_onoff  = 1;
  stLinger.l_linger = delay;

  if (SetSockOpt(SO_LINGER, &stLinger, sizeof(linger), SOL_SOCKET) == -1) {
    throw SocketException("[Socket::SetCloseWait] error", errno);
  }
}

void Socket::SetCloseWaitDefault() {
  linger stLinger;
  stLinger.l_onoff  = 0;
  stLinger.l_linger = 0;

  if (SetSockOpt(SO_LINGER, &stLinger, sizeof(linger), SOL_SOCKET) == -1) {
    throw SocketException("[Socket::SetCloseWaitDefault] error", errno);
  }
}

void Socket::SetTcpNoDelay() {
  int flag = 1;
  if (SetSockOpt(TCP_NODELAY, &flag, sizeof(int), IPPROTO_TCP) == -1) {
    throw SocketException("[Socket::SetTcpNoDelay] error", errno);
  }
}

void Socket::SetKeepAlive() {
  int flag = 1;
  if (SetSockOpt(SO_KEEPALIVE, &flag, sizeof(int), SOL_SOCKET) == -1) {
    throw SocketException("[Socket::SetKeepAlive] error", errno);
  }
}

void Socket::SetSendBufferSize(int sz) {
  if (SetSockOpt(SO_SNDBUF, &sz, sizeof(int), SOL_SOCKET) == -1) {
    throw SocketException("[Socket::SetSendBufferSize] error", errno);
  }
}

int Socket::GetSendBufferSize() {
  int sz;
  socklen_t len = sizeof(sz);
  if (GetSockOpt(SO_SNDBUF, &sz, len, SOL_SOCKET) == -1 ||
      len != sizeof(sz)) {
    throw SocketException("[Socket::GetSendBufferSize] error", errno);
  }
  return sz;
}

void Socket::SetRecvBufferSize(int sz) {
  if (SetSockOpt(SO_RCVBUF, &sz, sizeof(int), SOL_SOCKET) == -1) {
    throw SocketException("[Socket::SetRecvBufferSize] error", errno);
  }
}

int Socket::GetRecvBufferSize() {
  int sz;
  socklen_t len = sizeof(sz);
  if (GetSockOpt(SO_RCVBUF, &sz, len, SOL_SOCKET) == -1 ||
      len != sizeof(sz)) {
    throw SocketException("[Socket::GetRecvBufferSize] error", errno);
  }
  return sz;
}

// static
void Socket::SetBlock(int fd, bool bBlock) {
  int val = fcntl(fd, F_GETFL, 0);
  if (val == -1) {
    throw SocketException("[Socket::SetBlock] fcntl(F_GETFL) error", errno);
  }

  if (!bBlock) {
    val |= O_NONBLOCK;
  } else {
    val &= ~O_NONBLOCK;
  }

  if (fcntl(fd, F_SETFL, val) == -1) {
    throw SocketException("[Socket::SetBlock] fcntl(F_SETFL) error", errno);
  }
}

// static
void Socket::CreatePipe(int fds[2], bool bBlock) {
  if (::pipe(fds) != 0) {
    throw SocketException("[Socket::CreatePipe] pipe error", errno);
  }

  try {
    SetBlock(fds[0], bBlock);
    SetBlock(fds[1], bBlock);
  } catch (...) {
    ::close(fds[0]);
    ::close(fds[1]);
    throw;
  }
}

// static — uses SIOCGIFCONF (available on Linux and macOS)
std::vector<std::string> Socket::GetLocalHosts() {
  std::vector<std::string> result;

  Socket ts;
  ts.CreateSocket(SOCK_STREAM, AF_INET);

  int numaddrs     = 10;
  int old_ifc_len  = 0;
  struct ifconf ifc;

  while (true) {
    int bufsize  = numaddrs * static_cast<int>(sizeof(struct ifreq));
    ifc.ifc_len  = bufsize;
    ifc.ifc_buf  = static_cast<char *>(malloc(static_cast<size_t>(bufsize)));

    int rs = ioctl(ts.GetFd(), SIOCGIFCONF, &ifc);
    if (rs == -1) {
      free(ifc.ifc_buf);
      throw SocketException("[Socket::GetLocalHosts] ioctl error", errno);
    } else if (ifc.ifc_len == old_ifc_len) {
      break;
    } else {
      old_ifc_len = ifc.ifc_len;
    }

    numaddrs += 10;
    free(ifc.ifc_buf);
  }

  int numIfaces = ifc.ifc_len / static_cast<int>(sizeof(struct ifreq));
  struct ifreq *ifr = ifc.ifc_req;
  for (int i = 0; i < numIfaces; ++i) {
    if (ifr[i].ifr_addr.sa_family == AF_INET) {
      struct sockaddr_in *addr =
          reinterpret_cast<struct sockaddr_in *>(&ifr[i].ifr_addr);
      if (addr->sin_addr.s_addr != 0) {
        char sAddr[INET_ADDRSTRLEN] = "";
        inet_ntop(AF_INET, &addr->sin_addr, sAddr, sizeof(sAddr));
        result.push_back(sAddr);
      }
    }
  }

  free(ifc.ifc_buf);
  return result;
}

}  // namespace tinylib
