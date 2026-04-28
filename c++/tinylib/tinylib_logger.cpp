#include "tinylib_logger.h"
#include "tinylib_functor.h"
#include <cstring>
#include <iostream>

namespace tinylib {

// ---- LoggerRoll static members ----
bool         LoggerRoll::dyeing_flag_ = false;
ThreadMutex  LoggerRoll::dyeing_mutex_;
std::map<pthread_t, std::string> LoggerRoll::thread_id_map_;

void LoggerRoll::SetupThread(LoggerThreadGroup* thread_group) {
  assert(thread_group != nullptr);
  UnsetupThread();

  LockT<ThreadMutex> lock(mutex_);
  thread_group_ = thread_group;
  LoggerRollPtr self(this);
  thread_group_->RegisterLogger(self);
}

void LoggerRoll::UnsetupThread() {
  LockT<ThreadMutex> lock(mutex_);
  if (thread_group_ != nullptr) {
    thread_group_->Flush();
    LoggerRollPtr self(this);
    thread_group_->UnregisterLogger(self);
    thread_group_ = nullptr;
  }
  Flush();
}

void LoggerRoll::Write(const std::pair<int, std::string>& buffer) {
  pthread_t thread_id = 0;
  if (dyeing_flag_) {
    LockT<ThreadMutex> lock(dyeing_mutex_);
    auto it = thread_id_map_.find(pthread_self());
    if (it != thread_id_map_.end()) {
      thread_id = pthread_self();
    }
  }

  if (thread_group_) {
    buffer_.PushBack(std::make_pair(static_cast<int>(thread_id != 0), buffer.second));
  } else {
    std::deque<std::pair<int, std::string>> ds;
    ds.push_back(std::make_pair(static_cast<int>(thread_id != 0), buffer.second));
    Roll(ds);
  }
}

void LoggerRoll::Flush() {
  typename ThreadQueue<std::pair<int, std::string>>::QueueType qt;
  buffer_.Swap(qt);
  if (!qt.empty()) {
    Roll(qt);
  }
}

// ---- LoggerThreadGroup ----
LoggerThreadGroup::LoggerThreadGroup() : terminate_(false) {}

LoggerThreadGroup::~LoggerThreadGroup() {
  Flush();
  terminate_ = true;
  {
    Lock lock(*this);
    notifyAll();
  }
  thread_pool_.Stop();
  thread_pool_.WaitForAllDone();
}

void LoggerThreadGroup::Start(size_t thread_num) {
  thread_pool_.Init(thread_num);
  thread_pool_.Start();

  Functor<void> cmd(this, &LoggerThreadGroup::Run);
  Functor<void>::wrapper_type wrapper(cmd);
  for (size_t i = 0; i < thread_pool_.GetThreadNum(); i++) {
    thread_pool_.Exec(wrapper);
  }
}

void LoggerThreadGroup::RegisterLogger(LoggerRollPtr& l) {
  Lock lock(*this);
  loggers_.insert(l);
}

void LoggerThreadGroup::UnregisterLogger(LoggerRollPtr& l) {
  Lock lock(*this);
  loggers_.erase(l);
}

void LoggerThreadGroup::Flush() {
  LoggerSet snapshot;
  {
    Lock lock(*this);
    snapshot = loggers_;
  }
  for (auto it = snapshot.begin(); it != snapshot.end(); ++it) {
    try { it->Get()->Flush(); } catch (...) {}
  }
}

void LoggerThreadGroup::Run() {
  while (!terminate_) {
    {
      Lock lock(*this);
      timedWait(100);
    }
    Flush();
  }
}

// ---- LoggerBuffer ----
LoggerBuffer::LoggerBuffer() : roll_(), buffer_(nullptr), buffer_len_(0) {}

LoggerBuffer::LoggerBuffer(LoggerRollPtr roll, size_t buf_len)
    : roll_(roll), buffer_(nullptr), buffer_len_(static_cast<std::streamsize>(buf_len)) {
  setg(nullptr, nullptr, nullptr);
  if (roll_) {
    buffer_ = new char[buf_len];
    setp(buffer_, buffer_ + buf_len);
  } else {
    setp(nullptr, nullptr);
    buffer_len_ = 0;
  }
}

LoggerBuffer::~LoggerBuffer() {
  sync();
  delete[] buffer_;
}

std::streamsize LoggerBuffer::xsputn(const char_type* s, std::streamsize n) {
  if (!roll_) return n;
  return std::basic_streambuf<char>::xsputn(s, n);
}

void LoggerBuffer::Reserve(std::streamsize n) {
  if (n <= buffer_len_) return;
  if (n > kMaxBufferLength) n = kMaxBufferLength;

  std::streamsize cur_len = pptr() - pbase();
  char* p = new char[static_cast<size_t>(n)];
  memcpy(p, buffer_, static_cast<size_t>(cur_len));
  delete[] buffer_;
  buffer_     = p;
  buffer_len_ = n;

  setp(buffer_, buffer_ + buffer_len_);
  pbump(static_cast<int>(cur_len));
}

LoggerBuffer::int_type LoggerBuffer::overflow(int_type c) {
  if (!roll_) return 0;

  if (buffer_len_ >= kMaxBufferLength) {
    sync();
  } else {
    Reserve(buffer_len_ * 2);
  }

  if (std::char_traits<char_type>::eq_int_type(c, std::char_traits<char_type>::eof())) {
    return std::char_traits<char_type>::not_eof(c);
  }
  return sputc(c);
}

int LoggerBuffer::sync() {
  if (pptr() > pbase()) {
    std::streamsize len = pptr() - pbase();
    if (roll_) {
      roll_.Get()->Write(std::make_pair(0, std::string(pbase(), static_cast<size_t>(len))));
    }
    setp(pbase(), epptr());
  }
  return 0;
}

}  // namespace tinylib
