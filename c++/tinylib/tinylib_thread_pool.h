#ifndef TINYLIB_THREAD_POOL_H_
#define TINYLIB_THREAD_POOL_H_

#include "tinylib_functor.h"
#include "tinylib_monitor.h"
#include "tinylib_thread.h"
#include "tinylib_thread_queue.h"

#include <iostream>
#include <memory>
#include <set>
#include <vector>

namespace tinylib {

template <class ParentFunctor>
using Q_FunctorWrapper = FunctorWrapper<ParentFunctor>;
/////////////////////////////////////////////////
/**
 * @file Q_thread_pool.h
 * @brief �̳߳���,���loki�Լ�wbl��˼��.
 *
 * @author  jarodruan@tencent.com
 */
/////////////////////////////////////////////////
/**
 * @brief �߳��쳣
 */
struct ThreadPoolException : public Exception {
  ThreadPoolException(const std::string &buffer) : Exception(buffer){};
  ThreadPoolException(const std::string &buffer, int err)
      : Exception(buffer, err){};
  ~ThreadPoolException() throw(){};
};

/**
 * @brief ��ͨ�̳߳���, ��Q_functor, Q_functorwrapper���ʹ��.
 *
 * ʹ�÷�ʽ˵��:
 * 1 ����Q_functorwrapper��װһ������
 * 2 ��Q_threadpool�Ե��ý���ִ��
 * ����ʾ��������μ�:test/test_Q_thread_pool.cpp
 */
class ThreadPool : public ThreadLock {
public:
  /**
   * @brief ���캯��
   *
   */
  ThreadPool();

  /**
   * @brief ����, ��ֹͣ�����߳�
   */
  ~ThreadPool();

  /**
   * @brief ��ʼ��.
   *
   * @param num �����̸߳���
   */
  void Init(size_t num);

  /**
   * @brief ��ȡ�̸߳���.
   *
   * @return size_t �̸߳���
   */
  size_t GetThreadNum() {
    ThreadLock::Lock sync(thread_mutex_);
    return job_thread_.size();
  }

  /**
   * @brief ��ȡ�̳߳ص�������(exec���ӽ�ȥ��).
   *
   * @return size_t �̳߳ص�������
   */
  size_t GetJobNum() { return job_queue_.Size(); }

  /**
   * @brief ֹͣ�����߳�
   */
  void Stop();

  /**
   * @brief ���������߳�
   */
  void Start();

  /**
   * @brief ���������̲߳�, ִ�г�ʼ������.
   *
   * @param ParentFunctor
   * @param tf
   */
  template <class ParentFunctor>
  void Start(const FunctorWrapper<ParentFunctor> &tf) {
    for (size_t i = 0; i < job_thread_.size(); i++) {
      start_queue_.PushBack(new FunctorWrapper<ParentFunctor>(tf));
    }

    Start();
  }

  /**
   * @brief ���Ӷ����̳߳�ִ�У��ú������Ϸ��أ�
   *  	  �̳߳ص��߳�ִ�ж���
   */
  template <class ParentFunctor>
  void Exec(const FunctorWrapper<ParentFunctor> &tf) {
    job_queue_.PushBack(new FunctorWrapper<ParentFunctor>(tf));
  }

  /**
   * @brief �ȴ����й���ȫ������(����������,
   * �޿����߳�).
   *
   * @param millsecond �ȴ���ʱ��(ms), -1:��Զ�ȴ�
   * @return            true, ���й������������
   * 				     false,��ʱ�˳�
   */
  bool WaitForAllDone(int milliseconds = -1);

public:
  /**
   * @brief �߳����ݻ���,�����̵߳�˽�����ݼ̳��ڸ���
   */
  class ThreadData {
  public:
    /**
     * @brief ����
     */
    ThreadData(){};
    /**
     * @brief ����
     */
    virtual ~ThreadData(){};

    /**
     * @brief ��������.
     *
     * @param T
     * @return ThreadData*
     */
    template <typename T> static T *makeThreadData() { return new T; }
  };

  /**
   * @brief �����߳�����.
   *
   * @param p �߳�����
   */
  static void SetThreadData(ThreadData *p);

  /**
   * @brief ��ȡ�߳�����.
   *
   * @return ThreadData* �߳�����
   */
  static ThreadData *GetThreadData();

  /**
   * @brief �����߳�����, key��Ҫ�Լ�ά��.
   *
   * @param pkey �߳�˽������key
   * @param p    �߳�ָ��
   */
  static void SetThreadData(pthread_key_t pkey, ThreadData *p);

  /**
   * @brief ��ȡ�߳�����, key��Ҫ�Լ�ά��.
   *
   * @param pkey �߳�˽������key
   * @return     ָ���̵߳�ThreadData*ָ��
   */
  static ThreadData *GetThreadData(pthread_key_t pkey);

protected:
  /**
   * @brief �ͷ���Դ.
   *
   * @param p
   */
  static void destructor(void *p);

  /**
   * @brief ��ʼ��key
   */
  class KeyInitialize {
  public:
    /**
     * @brief ��ʼ��key
     */
    KeyInitialize() {
      int ret =
          pthread_key_create(&ThreadPool::g_key, ThreadPool::destructor);
      if (ret != 0) {
        throw ThreadPoolException(
            "[ThreadPool::KeyInitialize] pthread_key_create error", ret);
      }
    }

    /**
     * @brief 释放key
     */
    ~KeyInitialize() { pthread_key_delete(ThreadPool::g_key); }
  };

  /**
   * @brief ��ʼ��key�Ŀ���
   */
  static KeyInitialize g_key_initialize;

  /**
   * @brief ����key
   */
  static pthread_key_t g_key;

protected:
  /**
   * @brief �̳߳��еĹ����߳�
   */
  class ThreadWorker : public Thread {
  public:
    /**
     * @brief �����̹߳��캯��.
     *
     * @param tpool
     */
    ThreadWorker(ThreadPool *tpool);

    /**
     * @brief ֪ͨ�����߳̽���
     */
    void Terminate();

  protected:
    /**
     * @brief ����
     */
    virtual void run() override;

  protected:
    /**
     * �̳߳�ָ��
     */
    ThreadPool *thread_pool_;

    /**
     * �Ƿ�����߳�
     */
    bool is_terminate_;
  };

protected:
  /**
   * @brief ���
   */
  void Clear();

  /**
   * @brief ��ȡ����, ���û������, ��ΪNULL.
   *
   * @return FunctorWrapperInterface*
   */
  FunctorWrapperInterface *Get(ThreadWorker *ptw);

  /**
   * @brief 获取启动任务
   *
   * @return FunctorWrapperInterface*
   */
  FunctorWrapperInterface *get();

  /**
   * @brief ������һ���߳�.
   *
   * @param ptw
   */
  void idle(ThreadWorker *ptw);

  /**
   * @brief ֪ͨ�ȴ�����������ϵĹ����߳�����
   */
  void notifyT();

  /**
   * @brief �Ƿ�������.
   *
   * @return bool
   */
  bool finish();

  /**
   * @brief �߳��˳�ʱ����
   */
  void exit();

  friend class ThreadWorker;

protected:
  /**
   * �������
   */
  ThreadQueue<FunctorWrapperInterface *> job_queue_;

  /**
   * ��������
   */
  ThreadQueue<FunctorWrapperInterface *> start_queue_;

  /**
   * �����߳�
   */
  std::vector<ThreadWorker *> job_thread_;

  /**
   * ��æ�߳�
   */
  std::set<ThreadWorker *> busy_thread_;

  /**
   * ������е���
   */
  ThreadLock thread_mutex_;

  /**
   * �Ƿ���������ִ�����
   */
  bool is_all_done_;
};

// Compatibility aliases for legacy code
using Q_ThreadPool = ThreadPool;
using Q_ThreadPool_Exception = ThreadPoolException;

} // namespace tinylib
#endif
