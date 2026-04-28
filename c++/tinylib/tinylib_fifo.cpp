#include "tinylib_fifo.h"

#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace tinylib {

// ================================ Fifo 类实现 ================================

Fifo::Fifo(bool owner) : owner_(owner), rw_mode_(kRead), fd_(-1) {}

Fifo::~Fifo() {
  if (owner_) {
    Close();
  }
}

void Fifo::Close() {
  if (fd_ >= 0) {
    ::close(fd_);
  }
  fd_ = -1;
}

int Fifo::Open(const std::string& path, RwMode rw_mode, mode_t mode) {
  rw_mode_ = rw_mode;
  path_name_ = path;

  // 检查读写模式参数有效性
  if (rw_mode_ != kRead && rw_mode_ != kWrite) {
    return -1;
  }

  // 创建FIFO文件，如果已存在则忽略错误
  if (::mkfifo(path_name_.c_str(), mode) == -1 && errno != EEXIST) {
    return -1;
  }

  // 根据模式打开FIFO文件
  if (rw_mode_ == kRead) {
    fd_ = ::open(path_name_.c_str(), O_NONBLOCK | O_RDONLY, 0664);
    if (fd_ < 0) {
      return -1;
    }
  }

  if (rw_mode_ == kWrite) {
    fd_ = ::open(path_name_.c_str(), O_NONBLOCK | O_WRONLY, 0664);
    if (fd_ < 0) {
      return -1;
    }
  }

  return 0;
}

int Fifo::Read(char* buffer, size_t max_size) {
  return ::read(fd_, buffer, max_size);
}

int Fifo::Write(const char* buffer, size_t buffer_len) {
  if (buffer_len == 0) {
    return 0;
  }
  return ::write(fd_, buffer, buffer_len);
}

}  // namespace tinylib
