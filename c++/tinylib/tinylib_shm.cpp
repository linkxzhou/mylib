#include "tinylib_shm.h"
#include <cassert>
#include <errno.h>

namespace tinylib {

Shm::Shm(size_t iShmSize, key_t iKey, bool bOwner) {
  init(iShmSize, iKey, bOwner);
}

Shm::~Shm() {
  if (_bOwner) {
    detach();
  }
}

void Shm::init(size_t iShmSize, key_t iKey, bool bOwner) {
  assert(_pshm == NULL);

  _bOwner = bOwner;

  //ע��_bCreate�ĸ�ֵλ��:��֤���߳���һ�������ʱ��Ҳ����������
  //��ͼ����
  if ((_shemID = shmget(iKey, iShmSize, IPC_CREAT | IPC_EXCL | 0666)) < 0) {
    _bCreate = false;
    //�п������Ѿ�����ͬ����key_shm,����ͼ����
    if ((_shemID = shmget(iKey, iShmSize, 0666)) < 0) {
      throw ShmException("[Shm::init()] shmget error", errno);
    }
  } else {
    _bCreate = true;
  }

  // try to access shm
  if ((_pshm = shmat(_shemID, NULL, 0)) == (char *)-1) {
    throw ShmException("[Shm::init()] shmat error", errno);
  }

  _shmSize = iShmSize;
  _shmKey = iKey;
}

int Shm::detach() {
  int iRetCode = 0;
  if (_pshm != NULL) {
    iRetCode = shmdt(_pshm);

    _pshm = NULL;
  }

  return iRetCode;
}

int Shm::del() {
  int iRetCode = 0;
  if (_pshm != NULL) {
    iRetCode = shmctl(_shemID, IPC_RMID, 0);

    _pshm = NULL;
  }

  return iRetCode;
}

} // namespace tinylib
