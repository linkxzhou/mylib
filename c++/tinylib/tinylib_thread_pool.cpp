#include "tinylib_common.h"
#include "tinylib_thread_pool.h"


#include <iostream>

namespace tinylib {

ThreadPool::ThreadWorker::ThreadWorker(ThreadPool *tpool)
    : thread_pool_(tpool), is_terminate_(false) {}

void ThreadPool::ThreadWorker::Terminate() {
  is_terminate_ = true;
  thread_pool_->notifyT();
}

void ThreadPool::ThreadWorker::run() {
  //���ó�ʼ������
  FunctorWrapperInterface *pst = thread_pool_->get();
  if (pst) {
    try {
      (*pst)();
    } catch (...) {
    }
    delete pst;
    pst = NULL;
  }

  //���ô�������
  while (!is_terminate_) {
    FunctorWrapperInterface *pfw = thread_pool_->get();
    if (pfw != NULL) {
      std::unique_ptr<FunctorWrapperInterface> apfw(pfw);

      try {
        (*pfw)();
      } catch (...) {
      }

      thread_pool_->idle(this);
    }
  }

  //����
  thread_pool_->exit();
}

//////////////////////////////////////////////////////////////
//
//

ThreadPool::KeyInitialize ThreadPool::g_key_initialize;
pthread_key_t ThreadPool::g_key;

void ThreadPool::destructor(void *p) {
  ThreadData *ttd = (ThreadData *)p;
  if (ttd) {
    delete ttd;
  }
}

void ThreadPool::exit() {
  ThreadPool::ThreadData *p = GetThreadData();
  if (p) {
    delete p;
    int ret = pthread_setspecific(g_key, NULL);
    if (ret != 0) {
      throw ThreadPoolException(
          "[ThreadPool::SetThreadData] pthread_setspecific error", ret);
    }
  }

  job_queue_.Clear();
}

void ThreadPool::SetThreadData(ThreadPool::ThreadData *p) {
  ThreadPool::ThreadData *pOld = GetThreadData();
  if (pOld != NULL && pOld != p) {
    delete pOld;
  }

  int ret = pthread_setspecific(g_key, (void *)p);
  if (ret != 0) {
    throw ThreadPoolException(
        "[ThreadPool::SetThreadData] pthread_setspecific error", ret);
  }
}

ThreadPool::ThreadData *ThreadPool::GetThreadData() {
  return (ThreadData *)pthread_getspecific(g_key);
}

void ThreadPool::SetThreadData(pthread_key_t pkey, ThreadData *p) {
  ThreadPool::ThreadData *pOld = GetThreadData(pkey);
  if (pOld != NULL && pOld != p) {
    delete pOld;
  }

  int ret = pthread_setspecific(pkey, (void *)p);
  if (ret != 0) {
    throw ThreadPoolException(
        "[ThreadPool::SetThreadData] pthread_setspecific error", ret);
  }
}

ThreadPool::ThreadData *ThreadPool::GetThreadData(pthread_key_t pkey) {
  return (ThreadData *)pthread_getspecific(pkey);
}

ThreadPool::ThreadPool() : is_all_done_(true) {}

ThreadPool::~ThreadPool() {
  Stop();
  Clear();
}

void ThreadPool::Clear() {
  std::vector<ThreadWorker *>::iterator it = job_thread_.begin();
  while (it != job_thread_.end()) {
    delete (*it);
    ++it;
  }

  job_thread_.clear();
  busy_thread_.clear();
}

void ThreadPool::Init(size_t num) {
  Stop();

  Lock sync(*this);

  Clear();

  for (size_t i = 0; i < num; i++) {
    job_thread_.push_back(new ThreadWorker(this));
  }
}

void ThreadPool::Stop() {
  Lock sync(*this);

  std::vector<ThreadWorker *>::iterator it = job_thread_.begin();
  while (it != job_thread_.end()) {
    if ((*it)->IsAlive()) {
      (*it)->Terminate();
      (*it)->GetThreadControl().Join();
    }
    ++it;
  }
  is_all_done_ = true;
}

void ThreadPool::Start() {
  Lock sync(*this);

  std::vector<ThreadWorker *>::iterator it = job_thread_.begin();
  while (it != job_thread_.end()) {
    (*it)->Start();
    ++it;
  }
  is_all_done_ = false;
}

bool ThreadPool::finish() {
  return start_queue_.Empty() && job_queue_.Empty() && busy_thread_.empty() &&
         is_all_done_;
}

bool ThreadPool::WaitForAllDone(int millsecond) {
  Lock sync(thread_mutex_);

start1:
  //������кͷ�æ�̶߳��ǿյ�
  if (finish()) {
    return true;
  }

  //��Զ�ȴ�
  if (millsecond < 0) {
    thread_mutex_.timedWait(1000);
    goto start1;
  }

  int64_t iNow = Common::now2ms();
  int m = millsecond;
start2:

  bool b = thread_mutex_.timedWait(millsecond);
  //��ɴ�����
  if (finish()) {
    return true;
  }

  if (!b) {
    return false;
  }

  millsecond = std::max((int64_t)0, m - (Common::now2ms() - iNow));
  goto start2;

  return false;
}

FunctorWrapperInterface *ThreadPool::get() {
  FunctorWrapperInterface *pFunctorWrapper = NULL;
  if (!start_queue_.PopFront(pFunctorWrapper)) {
    return NULL;
  }

  return pFunctorWrapper;
}

void ThreadPool::idle(ThreadWorker *ptw) {
  Lock sync(thread_mutex_);
  busy_thread_.erase(ptw);

  //�޷�æ�߳�,
  //֪ͨ�ȴ����̳߳ؽ������߳��ѹ���
  if (busy_thread_.empty()) {
    is_all_done_ = true;
    thread_mutex_.notifyAll();
  }
}

void ThreadPool::notifyT() { job_queue_.NotifyAll(); }

} // namespace tinylib
