#include "tinylib_http_async.h"
#include "tinylib_common.h"

#include <cstring>

namespace tinylib {

// ---- AsyncRequest implementation ------------------------------------------------

HttpAsync::AsyncRequest::AsyncRequest(HttpRequest &http_request,
                                      HttpAsync::RequestCallbackPtr &callback)
    : callback_(callback) {
  bind_addr_set_ = false;
  request_buf_ = http_request.Encode();
  http_request.GetHostPort(host_, port_);
}

HttpAsync::AsyncRequest::~AsyncRequest() { DoClose(); }

void HttpAsync::AsyncRequest::DoClose() {
  if (socket_.IsValid()) {
    if (callback_) callback_->OnClose();
    if (http_async_) http_async_->Erase(uniq_id_);
    socket_.Close();
  }
}

void HttpAsync::AsyncRequest::SetBindAddr(const struct sockaddr *addr) {
  memcpy(&bind_addr_, addr, sizeof(struct sockaddr));
  bind_addr_set_ = true;
}

int HttpAsync::AsyncRequest::DoConnect() {
  socket_.CreateSocket();
  socket_.SetBlock(false);

  // Avoid TIME_WAIT state
  socket_.SetNoCloseWait();

  try {
    if (bind_addr_set_) {
      socket_.Bind(&bind_addr_, sizeof(bind_addr_));
    }

    int ret = socket_.ConnectNoThrow(host_, port_);

    if (ret < 0 && errno != EINPROGRESS) {
      socket_.Close();
      return ret;
    }
  } catch (std::exception &ex) {
    socket_.Close();
    return -1;
  }

  return 0;
}

int HttpAsync::AsyncRequest::DoConnect(struct sockaddr *proxy_addr) {
  socket_.CreateSocket();
  socket_.SetBlock(false);

  // Avoid TIME_WAIT state
  socket_.SetNoCloseWait();

  try {
    if (bind_addr_set_) {
      socket_.Bind(&bind_addr_, sizeof(bind_addr_));
    }

    int ret = socket_.ConnectNoThrow(proxy_addr);
    if (ret < 0 && errno != EINPROGRESS) {
      socket_.Close();
      return ret;
    }
  } catch (std::exception &ex) {
    socket_.Close();
    return -1;
  }

  return 0;
}

int HttpAsync::AsyncRequest::Recv(void *buf, uint32_t len, uint32_t flag) {
  int ret = ::recv(socket_.GetFd(), buf, len, flag);

  if (ret == 0) {
    return 0;
  } else if (ret < 0 && errno == EAGAIN) {
    return -1;
  } else if (ret < 0) {
    // Connection error
    return -2;
  }

  // Data received
  return ret;
}

int HttpAsync::AsyncRequest::Send(const void *buf, uint32_t len, uint32_t flag) {
  int ret = ::send(socket_.GetFd(), buf, len, flag);

  if (ret < 0 && errno == EAGAIN) {
    return -1;
  } else if (ret < 0) {
    return -2;
  }
  return ret;
}

void HttpAsync::AsyncRequest::Timeout() {
  try {
    DoClose();
    if (callback_) callback_->OnTimeout();
  } catch (std::exception &ex) {
    if (callback_) callback_->OnException(ex.what());
  } catch (...) {
    if (callback_) callback_->OnException("unknown error.");
  }
}

void HttpAsync::AsyncRequest::DoException() {
  std::string err("unknown error.");

  if (socket_.IsValid()) {
    int error;
    socklen_t len = sizeof(error);
    socket_.GetSockOpt(SO_ERROR, reinterpret_cast<void *>(&error), len, SOL_SOCKET);
    err = strerror(error);

    DoClose();
  }

  try {
    if (callback_) callback_->OnException(err);
  } catch (...) {
  }
}

void HttpAsync::AsyncRequest::DoRequest() {
  if (!socket_.IsValid()) return;

  int ret = -1;

  do {
    ret = -1;

    if (!request_buf_.empty()) {
      if ((ret = this->Send(request_buf_.c_str(), request_buf_.length(), 0)) >
          0) {
        request_buf_ = request_buf_.substr(ret);
      }
    }
  } while (ret > 0);

  // Connection error
  if (ret == -2) {
    DoException();
  }
}

void HttpAsync::AsyncRequest::DoReceive() {
  if (!socket_.IsValid()) return;

  int bytes_received = 0;

  char buff[8192] = {0};

  do {
    if ((bytes_received = this->Recv(buff, sizeof(buff), 0)) > 0) {
      response_buf_.append(buff, bytes_received);
    }
  } while (bytes_received > 0);

  if (bytes_received == -2) {
    DoException();
  } else {
    try {
      // Decode HTTP response
      bool ret = http_response_.IncrementDecode(response_buf_);

      // Notify callback once headers are available
      if (callback_ && !http_response_.GetHeaders().empty()) {
        bool bContinue = callback_->OnReceive(http_response_);
        if (!bContinue) {
          DoClose();
          return;
        }
      }

      // Check for connection close or complete response
      bool remote_closed = (bytes_received == 0);

      // Auto-close on remote close or complete decode
      if (remote_closed || ret) {
        DoClose();

        if (callback_)
          callback_->OnResponse(remote_closed, http_response_);
      }
    } catch (std::exception &ex) {
      if (callback_) callback_->OnException(ex.what());
    } catch (...) {
      if (callback_) callback_->OnException("unknown error.");
    }
  }
}

// ---- HttpAsync implementation ---------------------------------------------------

HttpAsync::HttpAsync() : terminate_(false) {
  bind_addr_set_ = false;

  timeout_queue_ = new HttpQueueType(10000);

  epoller_.Create(1024);
}

HttpAsync::~HttpAsync() {
  Terminate();

  delete timeout_queue_;
}

void HttpAsync::Start(int thread_num) {
  thread_pool_.Init(1);
  thread_pool_.Start();

  Functor<void> cmd(this, &HttpAsync::run);
  Functor<void>::wrapper_type wt(cmd);

  thread_pool_.Exec(wt);
}

void HttpAsync::WaitForAllDone(int millsecond) {
  time_t now = TimeProvider::GetInstance()->GetNow();

  while (timeout_queue_->Size() > 0) {
    if (millsecond < 0) {
      ThreadLock::Lock lock(*this);
      timedWait(100);
      continue;
    }

    {
      // Wait 100ms
      ThreadLock::Lock lock(*this);
      timedWait(100);
    }

    if ((TimeProvider::GetInstance()->GetNow() - now) >=
        (millsecond / 1000))
      break;
  }

  Terminate();
}

void HttpAsync::Erase(uint32_t uniq_id) {
  timeout_queue_->Erase(uniq_id);

  ThreadLock::Lock lock(*this);
  notify();
}

void HttpAsync::Terminate() {
  terminate_ = true;
  thread_pool_.WaitForAllDone();
}

void HttpAsync::OnTimeout(AsyncRequestPtr &ptr) { ptr->Timeout(); }

int HttpAsync::DoAsyncRequest(HttpRequest &http_request,
                              RequestCallbackPtr &callback, bool use_proxy,
                              struct sockaddr *addr) {
  int ret;

  AsyncRequestPtr req = AutoPtr<AsyncRequest>(
      new AsyncRequest(http_request, callback));

  if (bind_addr_set_) {
    req->SetBindAddr(&bind_addr_);
  }

  // Initiate non-blocking connect
  if (use_proxy) {
    ret = req->DoConnect(&proxy_addr_);
  } else if (nullptr != addr) {
    ret = req->DoConnect(addr);
  } else {
    ret = req->DoConnect();
  }

  if (ret < 0) return -1;

  uint32_t uniq_id = timeout_queue_->GenerateId();

  req->SetUniqId(uniq_id);

  req->SetHttpAsync(this);

  timeout_queue_->Push(req, uniq_id);

  epoller_.Add(req->GetFd(), uniq_id, EPOLLIN | EPOLLOUT);

  return 0;
}

int HttpAsync::SetBindAddr(const char *sBindAddr) {
  memset(&bind_addr_, 0, sizeof(bind_addr_));

  auto *p = reinterpret_cast<struct sockaddr_in *>(&bind_addr_);

  try {
    Socket::ParseAddr(sBindAddr, p->sin_addr);
  } catch (std::exception &ex) {
    return -1;
  }

  p->sin_family = AF_INET;
  p->sin_port = htons(0);

  bind_addr_set_ = true;

  return 0;
}


int HttpAsync::SetProxyAddr(const char *sProxyAddr) {
  std::vector<std::string> v = Common::sepstr<std::string>(sProxyAddr, ":");

  if (v.size() < 2) return -1;

  return SetProxyAddr(v[0].c_str(), Common::strto<uint16_t>(v[1]));
}

int HttpAsync::SetProxyAddr(const char *sHost, uint16_t iPort) {
  memset(&proxy_addr_, 0, sizeof(proxy_addr_));

  auto *p = reinterpret_cast<struct sockaddr_in *>(&proxy_addr_);

  try {
    Socket::ParseAddr(sHost, p->sin_addr);
  } catch (std::exception &ex) {
    return -1;
  }

  p->sin_family = AF_INET;
  p->sin_port = htons(iPort);

  return 0;
}

void HttpAsync::SetProxyAddr(const struct sockaddr *addr) {
  memcpy(&proxy_addr_, addr, sizeof(struct sockaddr));
}

void HttpAsync::Process(AsyncRequestPtr &p, int events) {
  if (events & (EPOLLERR | EPOLLHUP)) {
    p->DoException();
    return;
  }

  if (events & EPOLLIN) {
    p->DoReceive();
  }

  if (events & EPOLLOUT) {
    p->DoRequest();
  }
}

void HttpAsync::run() {
  HttpQueueType::DataFunctor df(&HttpAsync::OnTimeout);

  AsyncProcessType apt(&HttpAsync::Process);

  int64_t last_deal_timeout = 0;

  while (!terminate_) {
    try {
      struct timeval tv = {0, 0};
      TimeProvider::GetInstance()->GetNow(&tv);

      int64_t now = tv.tv_sec * 1000 + tv.tv_usec % 1000;
      if (last_deal_timeout + 500 < now) {
        last_deal_timeout = now;
        timeout_queue_->Timeout(df);
      }

      int num = epoller_.Wait(100);

      for (int i = 0; i < num; ++i) {
        struct epoll_event ev = epoller_.GetEvent(i);

        uint32_t uniq_id = (uint32_t)ev.data.u64;

        AsyncRequestPtr p = timeout_queue_->Get(uniq_id, false);

        if (!p) continue;

        Process(p, ev.events);
      }
    } catch (std::exception &ex) {
      std::cerr << "[HttpAsync::run] error:" << ex.what() << std::endl;
    }
  }
}

}  // namespace tinylib
