#ifndef TINYLIB_SEM_MUTEX_H
#define TINYLIB_SEM_MUTEX_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件实现了基于System V信号量的读写锁，用于进程间同步。
// 支持读锁、写锁和尝试加锁操作。
//
// 主要功能：
// 1. 基于System V信号量的读写锁
// 2. 支持读锁（多个进程可同时持有）
// 3. 支持写锁（独占锁）
// 4. 支持尝试加锁（非阻塞）
// 5. 自动创建或连接信号量
// 6. 进程间同步
//
// 使用注意事项：
// 1. 使用System V信号量，支持跨进程同步
// 2. 需要提供唯一的key_t作为标识
// 3. 读锁允许多个进程同时持有
// 4. 写锁是独占的，持有写锁时其他进程无法获取读锁或写锁
// 5. 使用SEM_UNDO标志，进程异常退出时自动释放锁
// 6. 信号量在系统中持久存在，需要手动删除
// 7. 注意避免死锁，不要在持有锁时再次加锁

#include "tinylib_lock.h"
#include <cerrno>
#include <cstring>
#include <string>
#include <sys/ipc.h>
#include <sys/sem.h>
#include <sys/types.h>

namespace tinylib {

/**
 * @brief 信号量互斥锁异常类
 */
struct SemMutexException : public LockException {
  explicit SemMutexException(const std::string& message) 
      : LockException(message) {}
  SemMutexException(const std::string& message, int err)
      : LockException(message, err) {}
  ~SemMutexException() noexcept {}
};

/**
 * @brief 基于System V信号量的读写锁
 * 
 * 使用System V信号量实现进程间的读写锁。
 * 支持读锁（共享锁）和写锁（独占锁）。
 */
class SemMutex {
public:
  /**
   * @brief 默认构造函数
   */
  SemMutex() : sem_id_(-1), sem_key_(-1) {}

  /**
   * @brief 构造函数，初始化信号量
   * @param key 信号量键值
   */
  explicit SemMutex(key_t key) : sem_id_(-1), sem_key_(-1) { 
    Init(key); 
  }

  /**
   * @brief 初始化信号量
   * @param key 信号量键值
   * @throw SemMutexException 如果初始化失败
   */
  void Init(key_t key) {
#if defined(__GNU_LIBRARY__) && !defined(_SEM_SEMUN_UNDEFINED)
    /* union semun is defined by including <sys/sem.h> */
#else
    /* according to X/OPEN we have to define it ourselves */
    union semun {
      int val;               /* value for SETVAL */
      struct semid_ds* buf;  /* buffer for IPC_STAT, IPC_SET */
      unsigned short* array; /* array for GETALL, SETALL */
                             /* Linux specific part: */
      struct seminfo* __buf; /* buffer for IPC_INFO */
    };
#endif

    int sem_id = -1;
    union semun arg;
    unsigned short array[2] = {0, 0};

    // 尝试创建新信号量
    if ((sem_id = semget(key, 2, IPC_CREAT | IPC_EXCL | 0666)) != -1) {
      arg.array = &array[0];

      if (semctl(sem_id, 0, SETALL, arg) == -1) {
        throw SemMutexException(
            "[SemMutex::Init] semctl error: " + std::string(strerror(errno)));
      }
    } else {
      // 信号量已存在，连接到它
      if (errno != EEXIST) {
        throw SemMutexException(
            "[SemMutex::Init] semget error: " + std::string(strerror(errno)));
      }

      if ((sem_id = semget(key, 2, 0666)) == -1) {
        throw SemMutexException(
            "[SemMutex::Init] connect sem error: " + 
            std::string(strerror(errno)));
      }
    }

    sem_key_ = key;
    sem_id_ = sem_id;
  }

  /**
   * @brief 获取信号量键值
   * @return 信号量键值
   */
  key_t GetKey() const { return sem_key_; }

  /**
   * @brief 获取信号量ID
   * @return 信号量ID
   */
  int GetId() const { return sem_id_; }

  /**
   * @brief 获取读锁
   * @return 0表示成功，-1表示失败
   * @note 多个进程可以同时持有读锁
   */
  int ReadLock() const {
    struct sembuf sops[2] = {{0, 0, SEM_UNDO}, {1, 1, SEM_UNDO}};
    size_t nsops = 2;
    int ret = -1;

    do {
      ret = semop(sem_id_, &sops[0], nsops);
    } while ((ret == -1) && (errno == EINTR));

    return ret;
  }

  /**
   * @brief 释放读锁
   * @return 0表示成功，-1表示失败
   */
  int UnReadLock() const {
    struct sembuf sops[1] = {{1, -1, SEM_UNDO}};
    size_t nsops = 1;
    int ret = -1;

    do {
      ret = semop(sem_id_, &sops[0], nsops);
    } while ((ret == -1) && (errno == EINTR));

    return ret;
  }

  /**
   * @brief 尝试获取读锁（非阻塞）
   * @return true表示成功获取锁
   * @throw SemMutexException 如果操作失败（非EAGAIN错误）
   */
  bool TryReadLock() const {
    struct sembuf sops[2] = {{0, 0, SEM_UNDO | IPC_NOWAIT},
                             {1, 1, SEM_UNDO | IPC_NOWAIT}};
    size_t nsops = 2;

    int ret = semop(sem_id_, &sops[0], nsops);
    if (ret == -1) {
      if (errno == EAGAIN) {
        return false;
      } else {
        throw SemMutexException(
            "[SemMutex::TryReadLock] semop error: " + 
            std::string(strerror(errno)));
      }
    }
    return true;
  }

  /**
   * @brief 获取写锁
   * @return 0表示成功，-1表示失败
   * @note 写锁是独占的，持有写锁时其他进程无法获取读锁或写锁
   */
  int WriteLock() const {
    struct sembuf sops[3] = {
        {0, 0, SEM_UNDO}, {1, 0, SEM_UNDO}, {0, 1, SEM_UNDO}};
    size_t nsops = 3;
    int ret = -1;

    do {
      ret = semop(sem_id_, &sops[0], nsops);
    } while ((ret == -1) && (errno == EINTR));

    return ret;
  }

  /**
   * @brief 释放写锁
   * @return 0表示成功，-1表示失败
   */
  int UnWriteLock() const {
    struct sembuf sops[1] = {{0, -1, SEM_UNDO}};
    size_t nsops = 1;
    int ret = -1;

    do {
      ret = semop(sem_id_, &sops[0], nsops);
    } while ((ret == -1) && (errno == EINTR));

    return ret;
  }

  /**
   * @brief 尝试获取写锁（非阻塞）
   * @return true表示成功获取锁
   * @throw SemMutexException 如果操作失败（非EAGAIN错误）
   */
  bool TryWriteLock() const {
    struct sembuf sops[3] = {{0, 0, SEM_UNDO | IPC_NOWAIT},
                             {1, 0, SEM_UNDO | IPC_NOWAIT},
                             {0, 1, SEM_UNDO | IPC_NOWAIT}};
    size_t nsops = 3;

    int ret = semop(sem_id_, &sops[0], nsops);
    if (ret == -1) {
      if (errno == EAGAIN) {
        return false;
      } else {
        throw SemMutexException(
            "[SemMutex::TryWriteLock] semop error: " + 
            std::string(strerror(errno)));
      }
    }

    return true;
  }

  /**
   * @brief 加锁（默认为写锁）
   * @return 0表示成功，-1表示失败
   */
  int lock() const { return WriteLock(); }

  /**
   * @brief 解锁（默认为写锁）
   * @return 0表示成功，-1表示失败
   */
  int unlock() const { return UnWriteLock(); }

  /**
   * @brief 尝试加锁（默认为写锁，非阻塞）
   * @return true表示成功获取锁
   */
  bool trylock() const { return TryWriteLock(); }

private:
  int sem_id_;      // 信号量ID
  key_t sem_key_;   // 信号量键值
};

// Compatibility aliases for legacy code
using Q_SemMutex = SemMutex;

}  // namespace tinylib

#endif  // TINYLIB_SEM_MUTEX_H
