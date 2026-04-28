#ifndef __Q_FILE_MUTEX_H
#define __Q_FILE_MUTEX_H

#include "tinylib_lock.h"
#include <string>

namespace tinylib {
using std::string;
/////////////////////////////////////////////////
/**
 * @file Q_file_mutex.h
 * @brief  �ļ�����.
 *
 * @author  jarodruan@tencent.com
 *
 */
/////////////////////////////////////////////////

/**
 * @brief  �쳣��
 */
struct FileMutexException : public LockException {
  FileMutexException(const string &buffer) : LockException(buffer){};
  FileMutexException(const string &buffer, int err)
      : LockException(buffer, err){};
  ~FileMutexException() throw(){};
};

/**
 * @brief  �ļ���, ע��:ֻ���ڽ��̼����.
 */
class FileMutex {
public:
  /**
   * @brief  ���캯��.
   */
  FileMutex();

  /**
   * @brief  ��������.
   */
  virtual ~FileMutex();

  /**
   * @brief  ��ʼ���ļ���.
   *
   * @param filename ���������ļ�������
   */
  void init(const std::string &filename);

  /**
   * @brief  �Ӷ���.
   *
   *@return 0-�ɹ�������-1-����ʧ��
   */
  int rlock();

  /**
   * @brief  �����.
   *
   * @return 0-�ɹ�������-1-����ʧ��
   */
  int unrlock();

  /**
   * @brief  ���Զ���.
   *
   * @throws FileMutexException
   * @return  �����ɹ��򷵻�false, ���򷵻�false
   */
  bool tryrlock();

  /**
   * @brief  ��д��.
   *
   * @return int
   */
  int wlock();

  /**
   * @brief  ��д��.
   */
  int unwlock();

  /**
   * @brief  ����д��.
   *
   * @return bool�������ɹ��򷵻�false,
   * ���򷵻�false
   * @throws FileMutexException
   */
  bool trywlock();

  /**
   * @brief  д��.
   *
   * @return int, 0 ��ȷ
   */
  int lock() { return wlock(); };

  /**
   * @brief  ��д��.
   */
  int unlock();

  /**
   * @brief  ���Խ���.
   *
   * @throws FileMutexException
   * @return int, 0 ��ȷ
   */
  bool trylock() { return trywlock(); };

protected:
  /**
   * @brief  ������.
   *
   * @param fd       �����õ��ļ�������
   * @param cmd      ��������ָ��
   * @param type     ����״̬���ֱ�ΪF_RDLCK ,F_WRLCK ,F_UNLCK
   * @param offset   ƫ����
   * @param whence   ��������ʼλ�ã����ַ�ʽ
   * @param len      ��������Ĵ�С
   * @return int���ɹ��򷵻�0�����д����򷵻�-1.
   */
  int lock(int fd, int cmd, int type, off_t offset, int whence, off_t len);

  /**
   * @brief  �Ƿ�������������.
   *
   * @param fd      �����õ��ļ�������
   * @param type    ����״̬���ֱ�ΪF_RDLCK ,F_WRLCK ,F_UNLCK
   * @param offset  ƫ����
   * @param whence  ��������ʼλ�ã����ַ�ʽ
   * @param len     ��������Ĵ�С
   * @return bool   ��������true����������false.
   */
  bool hasLock(int fd, int type, off_t offset, int whence, off_t len);

private:
  int fd_;
};

// Compatibility aliases for legacy code
using Q_FileMutex = FileMutex;

} // namespace tinylib

#endif
