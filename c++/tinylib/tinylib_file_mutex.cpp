#include "tinylib_file_mutex.h"
#include "tinylib_lock.h"
#include <cassert>
#include <sys/file.h>
#include <unistd.h>
#include <fcntl.h>


namespace tinylib {

FileMutex::FileMutex() { fd_ = -1; }

FileMutex::~FileMutex() { unlock(); }

void FileMutex::init(const std::string &filename) {
  if (filename.empty()) {
    throw FileMutexException("[FileMutex::init] filename is empty");
  }

  if (fd_ > 0) {
    ::close(fd_);
  }
  fd_ = open(filename.c_str(), O_RDWR | O_CREAT, 0660);
  if (fd_ < 0) {
    throw FileMutexException(
        "[FileMutex::init] open '" + filename + "' error", errno);
  }
}

int FileMutex::rlock() {
  assert(fd_ > 0);

  return lock(fd_, F_SETLKW, F_RDLCK, 0, 0, 0);
}

int FileMutex::unrlock() { return unlock(); }

bool FileMutex::tryrlock() { return hasLock(fd_, F_RDLCK, 0, 0, 0); }

int FileMutex::wlock() {
  assert(fd_ > 0);

  return lock(fd_, F_SETLKW, F_WRLCK, 0, 0, 0);
}

int FileMutex::unwlock() { return unlock(); }

bool FileMutex::trywlock() { return hasLock(fd_, F_WRLCK, 0, 0, 0); }

int FileMutex::unlock() { return lock(fd_, F_SETLK, F_UNLCK, 0, 0, 0); }

int FileMutex::lock(int fd, int cmd, int type, off_t offset, int whence,
                      off_t len) {
  struct flock lock;
  lock.l_type = type;
  lock.l_start = offset;
  lock.l_whence = whence;
  lock.l_len = len;

  return fcntl(fd, cmd, &lock);
}

bool FileMutex::hasLock(int fd, int type, off_t offset, int whence,
                          off_t len) {
  struct flock lock;
  lock.l_type = type;
  lock.l_start = offset;
  lock.l_whence = whence;
  lock.l_len = len;

  if (fcntl(fd, F_GETLK, &lock) == -1) {
    throw FileMutexException("[FileMutex::hasLock] fcntl error", errno);
  }

  if (lock.l_type == F_UNLCK) {
    return false;
  }

  return true;
}

} // namespace tinylib
