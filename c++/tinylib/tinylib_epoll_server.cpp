#include "tinylib_clientsocket.h"
#include "tinylib_common.h"
#include "tinylib_epoll_server.h"

//#include "AppProtocol.h"
#include <arpa/inet.h>
#include <cassert>
#include <iostream>
#include <net/if_arp.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>


namespace tinylib {

#define H64(x) (((uint64_t)x) << 32)

//////////////////////////////////////////////////////////////////////////////////////////////////////////////
// handle��ʵ��
EpollServer::Handle::Handle()
    : _pEpollServer(NULL), _handleGroup(NULL), _iWaitTime(100) {}

EpollServer::Handle::~Handle() {}

void EpollServer::Handle::handleClose(const RecvData &stRecvData) {}

void EpollServer::Handle::sendResponse(uint32_t uid,
                                         const string &sSendBuffer,
                                         const string &ip, int port) {
  _pEpollServer->send(uid, sSendBuffer, ip, port);
}

void EpollServer::Handle::close(uint32_t uid) { _pEpollServer->close(uid); }

void EpollServer::Handle::handleTimeout(const RecvData &stRecvData) {
  _pEpollServer->error("[Handle::handleTimeout] queue timeout, close [" +
                       stRecvData.ip + ":" + Common::tostr(stRecvData.port) +
                       "].");

  close(stRecvData.uid);
}

void EpollServer::Handle::handleOverload(const RecvData &stRecvData) {
  _pEpollServer->error(
      "[Handle::handleOverload] adapter '" + stRecvData.adapter->getName() +
      "',over load:" +
      Common::tostr(stRecvData.adapter->getRecvBufferSize()) + ">" +
      Common::tostr(stRecvData.adapter->getQueueCapacity()) + ".");

  close(stRecvData.uid);
}

void EpollServer::Handle::run() {
  initialize();

  handleImp();
}

bool EpollServer::Handle::allAdapterIsEmpty() {
  map<string, BindAdapterPtr> &adapters = _handleGroup->adapters;

  for (map<string, BindAdapterPtr>::iterator it = adapters.begin();
       it != adapters.end(); ++it) {
    BindAdapterPtr &adapter = it->second;

    if (adapter->getRecvBufferSize() > 0) {
      return false;
    }
  }
  return true;
}

bool EpollServer::Handle::allFilterIsEmpty() { return true; }

void EpollServer::Handle::setEpollServer(EpollServer *pEpollServer) {
  ThreadLock::Lock lock(*this);

  _pEpollServer = pEpollServer;
}

EpollServer *EpollServer::Handle::getEpollServer() { return _pEpollServer; }

void EpollServer::Handle::setHandleGroup(
    EpollServer::HandleGroupPtr &pHandleGroup) {
  ThreadLock::Lock lock(*this);

  _handleGroup = pHandleGroup;
}

EpollServer::HandleGroupPtr &EpollServer::Handle::getHandleGroup() {
  return _handleGroup;
}

void EpollServer::Handle::notifyFilter() {
  ThreadLock::Lock lock(_handleGroup->monitor);

  //�����������������handle�أ�
  _handleGroup->monitor.notifyAll();
}

void EpollServer::Handle::setWaitTime(uint32_t iWaitTime) {
  ThreadLock::Lock lock(*this);

  _iWaitTime = iWaitTime;
}

void EpollServer::Handle::handleImp() {
  startHandle();

  while (!getEpollServer()->isTerminate()) {
    {
      ThreadLock::Lock lock(_handleGroup->monitor);

      if (allAdapterIsEmpty() && allFilterIsEmpty()) {
        _handleGroup->monitor.timedWait(_iWaitTime);
      }
    }

    //�ϱ�����
    heartbeat();

    //Ϊ��ʵ���������߼��ĵ��̻߳�,��ÿ��ѭ���и�ҵ����������Ϣ�Ļ���
    handleAsyncResponse();
    handleCustomMessage(true);

    RecvData *recv = NULL;

    map<string, BindAdapterPtr> &adapters = _handleGroup->adapters;

    for (map<string, BindAdapterPtr>::iterator it = adapters.begin();
         it != adapters.end(); ++it) {
      BindAdapterPtr &adapter = it->second;

      try {

        while (adapter->waitForRecvQueue(recv, 0)) {
          //�ϱ�����
          heartbeat();

          //Ϊ��ʵ���������߼��ĵ��̻߳�,��ÿ��ѭ���и�ҵ����������Ϣ�Ļ���
          handleAsyncResponse();

          RecvData &stRecvData = *recv;

          time_t now = TimeProvider::GetInstance()->GetNow();

          stRecvData.adapter = adapter;

          //�����ѳ��� overload
          if (stRecvData.isOverload) {
            handleOverload(stRecvData);
          }
          //�ر����ӵ�֪ͨ��Ϣ
          else if (stRecvData.isClosed) {
            handleClose(stRecvData);
          }
          //�����ڶ������Ѿ���ʱ��
          else if ((now - stRecvData.recvTimeStamp) * 1000 >
                   adapter->getQueueTimeout()) {
            handleTimeout(stRecvData);
          } else {
            handle(stRecvData);
          }
          handleCustomMessage(false);

          delete recv;
          recv = NULL;
        }
      } catch (std::exception &ex) {
        if (recv) {
          close(recv->uid);
          delete recv;
          recv = NULL;
        }

        getEpollServer()->error("[Handle::handleImp] error:" +
                                string(ex.what()));
      } catch (...) {
        if (recv) {
          close(recv->uid);
          delete recv;
          recv = NULL;
        }

        getEpollServer()->error("[Handle::handleImp] unknown error");
      }
    }
  }

  stopHandle();
}
///////////////////////BindAdapter///////////////////////

EpollServer::Adapter_ShmQueue::Adapter_ShmQueue() : _shmKey(0), _shmSize(0) {}

bool EpollServer::Adapter_ShmQueue::initialize() {
  _shm.init(_shmSize, _shmKey, false);

  if (_shm.iscreate()) {
    _shmQueue.Create(_shm.getPointer(), _shmSize);
  } else {
    _shmQueue.Connect(_shm.getPointer(), _shmSize);
  }

  return true;
}

void EpollServer::Adapter_ShmQueue::push_back(const RecvQueue_type &qdata) {
  Lock lock(*this);

  for (RecvQueue_type::const_iterator it = qdata.begin(); it != qdata.end();
       it++) {
    if ((*it)->isClosed == true) {
      _memQueue.push_back(*it);
    } else if (_push_back(*it) == false) {
      (*it)->isOverload = true;

      _memQueue.push_back(*it);
    }

    notify();
  }
}

bool EpollServer::Adapter_ShmQueue::pop_front(RecvData *&data,
                                                size_t millsecond) {
  Lock lock(*this);

  if (_shmQueue.IsEmpty() && _memQueue.empty()) {
    if (millsecond == 0) {
      return false;
    }
    if (millsecond == (size_t)-1) {
      wait();
    } else {
      if (!timedWait(millsecond)) {
        return false;
      }
    }
  }

  if (!_memQueue.empty()) {
    data = _memQueue.front();
    _memQueue.pop_front();
    return true;
  }

  if (!_shmQueue.IsEmpty()) {
    return _pop_front(data);
  }

  return false;
}

bool EpollServer::Adapter_ShmQueue::_push_back(
    const RecvData *const &data) {
  if (_shmQueue.IsFull(sizeof(struct shmHeader) + data->buffer.size())) {
    return false;
  }

  struct shmHeader head;
  head.uid = data->uid;
  head.port = data->port;
  head.recvTimeStamp = data->recvTimeStamp;
  head.isOverload = data->isOverload;
  head.isClosed = data->isClosed;
  strncpy(head.ip, data->ip.c_str(), sizeof(head.ip));

  string sBuffer;
  sBuffer.reserve(sizeof(struct shmHeader) + data->buffer.size());
  sBuffer.append((char *)&head, sizeof(struct shmHeader));
  sBuffer.append(data->buffer);

  return _shmQueue.PushBack((const char *)sBuffer.data(), sBuffer.size());
}

bool EpollServer::Adapter_ShmQueue::_pop_front(RecvData *&data) {
  string sBuffer;
  if (_shmQueue.PopFront(sBuffer) == false) {
    return false;
  }

  if (sBuffer.size() < sizeof(struct shmHeader)) {
    return false;
  }

  struct shmHeader *head = (struct shmHeader *)sBuffer.data();

  data = new RecvData();
  data->uid = head->uid;
  data->ip = head->ip;
  data->port = head->port;
  data->recvTimeStamp = head->recvTimeStamp;
  data->isOverload = head->isOverload;
  data->isClosed = head->isClosed;
  data->buffer.assign((char *)sBuffer.data() + sizeof(struct shmHeader),
                      sBuffer.size() - sizeof(struct shmHeader));

  return true;
}

size_t EpollServer::Adapter_ShmQueue::getQueueSize() {
  Lock lock(*this);

  return _shmQueue.ElementCount() + _memQueue.size();
}

EpollServer::BindAdapter::BindAdapter(EpollServer *pEpollServer)
    : _pEpollServer(pEpollServer), _handleGroup(NULL), _pf(echo_protocol),
      _hf(echo_header_filter), _name(""), _handleGroupName(""),
      _iMaxConns(DEFAULT_MAX_CONN), _iCurConns(0), _iHandleNum(0),
      _eOrder(ALLOW_DENY), _iQueueCapacity(DEFAULT_QUEUE_CAP),
      _iQueueTimeout(DEFAULT_QUEUE_TIMEOUT / 1000), _iHeaderLen(0),
      _iHeartBeatTime(0), _protocolName("taf"), _bUseShm(false),
      _bUseBusCommu(false), _sizeBusCommu(1 * 1024 * 1024),
      _iLoadedFactor(100) {}

EpollServer::BindAdapter::~BindAdapter() {
  // adapter������ʱ��, ����Ҫ�˳�
  _pEpollServer->terminate();
  for (std::map<string, BusCommu *>::iterator it = _mapBusCommu.begin();
       it != _mapBusCommu.end(); it++) {
    delete it->second;
  }
}

void EpollServer::BindAdapter::initialize() {
  if (_bUseShm) {
    _shmQueue.initialize();
  }
}

void EpollServer::BindAdapter::setShm(int iKey, int iSize) {
  if (iKey > 0 && iSize > 0) {
    _shmQueue.setShmKey(static_cast<key_t>(iKey));
    _shmQueue.setShmSize(static_cast<size_t>(iSize));

    _bUseShm = true;
  }
}

void EpollServer::BindAdapter::setProtocolName(const string &name) {
  ThreadLock::Lock lock(*this);

  _protocolName = name;
}

const string &EpollServer::BindAdapter::getProtocolName() {
  return _protocolName;
}

bool EpollServer::BindAdapter::isTafProtocol() {
  return (_protocolName == "taf");
}

bool EpollServer::BindAdapter::isIpAllow(const string &ip) const {
  ThreadLock::Lock lock(*this);

  if (_eOrder == ALLOW_DENY) {
    if (Common::matchPeriod(ip, _vtAllow)) {
      return true;
    }
    if (Common::matchPeriod(ip, _vtDeny)) {
      return false;
    }
  } else {
    if (Common::matchPeriod(ip, _vtDeny)) {
      return false;
    }
    if (Common::matchPeriod(ip, _vtAllow)) {
      return true;
    }
  }
  return _vtAllow.size() == 0;
}

void EpollServer::BindAdapter::insertRecvQueue(
    const RecvQueue::QueueType &vtRecvData, bool bPushBack) {
  if (_bUseShm) {
    _shmQueue.push_back(vtRecvData);
  } else {
    if (bPushBack) {
      _rbuffer.PushBack(vtRecvData);
    } else {
      _rbuffer.PushFront(vtRecvData);
    }
  }

  ThreadLock::Lock lock(_handleGroup->monitor);

  _handleGroup->monitor.notify();
}

bool EpollServer::BindAdapter::waitForRecvQueue(RecvData *&recv,
                                                  uint32_t iWaitTime) {
  if (_bUseShm) {
    return _shmQueue.pop_front(recv, iWaitTime);
  } else {
    return _rbuffer.PopFront(recv, iWaitTime);
  }
}

size_t EpollServer::BindAdapter::getRecvBufferSize() {
  if (_bUseShm) {
    return _shmQueue.getQueueSize();
  } else {
    return _rbuffer.Size();
  }
}

EpollServer *EpollServer::BindAdapter::getEpollServer() {
  return _pEpollServer;
}

int EpollServer::BindAdapter::echo_protocol(string &r, string &o) {
  o = r;

  r = "";

  return 1;
}

int EpollServer::BindAdapter::echo_header_filter(int i, string &o) {
  return 1;
}

void EpollServer::BindAdapter::setHandleGroupName(
    const string &handleGroupName) {
  _handleGroupName = handleGroupName;
}

string EpollServer::BindAdapter::getHandleGroupName() const {
  return _handleGroupName;
}

void EpollServer::BindAdapter::setName(const string &name) {
  ThreadLock::Lock lock(*this);

  _name = name;
}

string EpollServer::BindAdapter::getName() const { return _name; }

int EpollServer::BindAdapter::getHandleNum() { return _iHandleNum; }

void EpollServer::BindAdapter::setHandleNum(int n) {
  ThreadLock::Lock lock(*this);

  _iHandleNum = n;
}

int EpollServer::BindAdapter::getQueueCapacity() const {
  return _iQueueCapacity;
}

void EpollServer::BindAdapter::setQueueCapacity(int n) {
  _iQueueCapacity = n;
}

bool EpollServer::BindAdapter::isOverload() {
  return _iQueueCapacity > 0 && (int)_rbuffer.Size() > _iQueueCapacity;
}

void EpollServer::BindAdapter::setLoadFactor(size_t load) {
  _iLoadedFactor = load > 10 ? load : _iLoadedFactor;
}

void EpollServer::BindAdapter::setQueueTimeout(int t) {
  if (t >= MIN_QUEUE_TIMEOUT) {
    _iQueueTimeout = t / 1000;
  } else {
    _iQueueTimeout = MIN_QUEUE_TIMEOUT / 1000;
  }
}

int EpollServer::BindAdapter::getQueueTimeout() const {
  return _iQueueTimeout * 1000;
}

void EpollServer::BindAdapter::setEndpoint(const string &str) {
  ThreadLock::Lock lock(*this);

  _ep.Parse(str);
}

Endpoint EpollServer::BindAdapter::getEndpoint() const { return _ep; }

Socket &EpollServer::BindAdapter::getSocket() { return _s; }

void EpollServer::BindAdapter::setMaxConns(int iMaxConns) {
  _iMaxConns = iMaxConns;
}

size_t EpollServer::BindAdapter::getMaxConns() const { return _iMaxConns; }

void EpollServer::BindAdapter::setHeartBeatTime(time_t t) {
  ThreadLock::Lock lock(*this);

  _iHeartBeatTime = t;
}

time_t EpollServer::BindAdapter::getHeartBeatTime() const {
  return _iHeartBeatTime;
}

void EpollServer::BindAdapter::setOrder(EOrder eOrder) { _eOrder = eOrder; }

void EpollServer::BindAdapter::setAllow(const vector<string> &vtAllow) {
  ThreadLock::Lock lock(*this);

  _vtAllow = vtAllow;
}

void EpollServer::BindAdapter::setDeny(const vector<string> &vtDeny) {
  ThreadLock::Lock lock(*this);

  _vtDeny = vtDeny;
}

EpollServer::BindAdapter::EOrder
EpollServer::BindAdapter::getOrder() const {
  return _eOrder;
}

vector<string> EpollServer::BindAdapter::getAllow() const {
  ThreadLock::Lock lock(*this);

  return _vtAllow;
}

vector<string> EpollServer::BindAdapter::getDeny() const {
  ThreadLock::Lock lock(*this);

  return _vtDeny;
}

bool EpollServer::BindAdapter::isLimitMaxConnection() const {
  return _iCurConns + 1 > _iMaxConns;
}

void EpollServer::BindAdapter::decreaseNowConnection() { --_iCurConns; }

void EpollServer::BindAdapter::increaseNowConnection() { ++_iCurConns; }

size_t EpollServer::BindAdapter::getNowConnection() const {
  return static_cast<int>(_iCurConns);
}

vector<EpollServer::ConnStatus> EpollServer::BindAdapter::getConnStatus() {
  return _pEpollServer->getConnStatus(_s.GetFd());
}

void EpollServer::BindAdapter::setProtocol(
    const EpollServer::ProtocolFunctor &pf, int iHeaderLen,
    const HeaderFilterFunctor &hf) {
  _pf = pf;

  _hf = hf;

  _iHeaderLen = iHeaderLen;
}

EpollServer::ProtocolFunctor &EpollServer::BindAdapter::getProtocol() {
  return _pf;
}

EpollServer::HeaderFilterFunctor &
EpollServer::BindAdapter::getHeaderFilterFunctor() {
  return _hf;
}

int EpollServer::BindAdapter::getHeaderFilterLen() { return _iHeaderLen; }

void EpollServer::BindAdapter::initBusCommu(BusCommu *pcommu) {
  //�򿪴ӿͻ��˵�����˵�FIFO�Լ�Mmap
  if (pcommu->c2sFifo.Open(pcommu->c2sFifoName, Fifo::kRead) != 0) {
    throw Exception("open read fifo (" + pcommu->c2sFifoName + ") fail",
                      errno);
  }

  pcommu->c2sMmap.mmap(pcommu->c2sMmapName.c_str(), pcommu->c2sMmapSize);

  if (pcommu->c2sMmap.IsCreate()) {
    pcommu->c2sMemQueue.Create((char *)pcommu->c2sMmap.GetPointer(),
                               pcommu->c2sMmapSize);
  } else {
    std::cout << "begin attach c2s" << std::endl;
    pcommu->c2sMemQueue.Attach((char *)pcommu->c2sMmap.GetPointer(),
                               pcommu->c2sMmapSize);
    std::cout << "end attach c2s" << std::endl;
  }

  //�򿪴ӷ���˵��Ŀͻ���FIFO�Լ�Mmap
  if (pcommu->s2cFifo.Open(pcommu->s2cFifoName, Fifo::kWrite) != 0 &&
      errno != ENXIO) {
    throw Exception("open write fifo (" + pcommu->s2cFifoName + ") fail",
                      errno);
  }

  pcommu->s2cMmap.mmap(pcommu->s2cMmapName.c_str(), pcommu->s2cMmapSize);

  if (pcommu->s2cMmap.IsCreate()) {
    pcommu->s2cMemQueue.Create((char *)pcommu->s2cMmap.GetPointer(),
                               pcommu->s2cMmapSize);
  } else {
    std::cout << "begin attach s2c" << std::endl;
    pcommu->s2cMemQueue.Attach((char *)pcommu->s2cMmap.GetPointer(),
                               pcommu->s2cMmapSize);
    std::cout << "end attach s2c" << std::endl;
  }
}

void EpollServer::BindAdapter::rstBusConnection(BusCommu *pcommu) {
  BusCommu *pNewCommu;
  try {
    pNewCommu = new BusCommu();
    pNewCommu->CommuKey = pcommu->CommuKey;
    pNewCommu->c2sFifoName = pcommu->c2sFifoName;
    pNewCommu->c2sMmapName = pcommu->c2sMmapName;
    pNewCommu->c2sMmapSize = pcommu->c2sMmapSize;
    pNewCommu->s2cFifoName = pcommu->s2cFifoName;
    pNewCommu->s2cMmapName = pcommu->s2cMmapName;
    pNewCommu->s2cMmapSize = pcommu->s2cMmapSize;

    delete pcommu;

    initBusCommu(pNewCommu);

    _mapBusCommu[pNewCommu->CommuKey] = pNewCommu;

    //����ͨѶ������뵽Epoll�¼���
    _pEpollServer->addBusConnection(new BusConnection(this, pNewCommu));
  } catch (Exception &ex) {
    _pEpollServer->debug(string("[TAF][rstBusConnection]Exception:") +
                         ex.what());
    if (pNewCommu)
      delete pNewCommu;
    throw ex;
  }
}

EpollServer::BindAdapter::BusCommu *
EpollServer::BindAdapter::connectBusCommu(const string &sIdName,
                                            const string &sCommuKey) {
  //��鵱ǰ�󶨶˿��Ƿ�����ʹ�ù����ڴ�ͨ��
  if (_bUseBusCommu == false) {
    throw Exception("server config: don't use bus commu");
  }

  //��ѯ��ǰ�Ѿ�������ͨѶ���
  std::map<std::string, BusCommu *>::iterator it = _mapBusCommu.find(sCommuKey);
  if (it != _mapBusCommu.end()) {
    return it->second;
  }

  //�ùؼ����ϵĹ����ڴ�ͨ�Ż�û�򿪣����´򿪻����½�һ��
  BusCommu *pcommu;
  try {
    pcommu = new BusCommu();
    static int iNo = 1;

    //��ѯ�Ƿ�����ǰ��������ͨѶ���
    if (File::IsFileExist(_sBusCommuPath + "/" + sCommuKey + "_c2s.mmap")) {
      pcommu->CommuKey = sCommuKey;
    } else {
      pcommu->CommuKey = sIdName + "_" + Common::tm2str(time(NULL)) + "_" +
                         Common::tostr(iNo++);
    }

    //��FIFO�Լ�Mmap
    pcommu->c2sFifoName = _sBusCommuPath + "/" + pcommu->CommuKey + "_c2s.fifo";
    pcommu->c2sMmapName = _sBusCommuPath + "/" + pcommu->CommuKey + "_c2s.mmap";
    pcommu->c2sMmapSize = _sizeBusCommu;
    pcommu->s2cFifoName = _sBusCommuPath + "/" + pcommu->CommuKey + "_s2c.fifo";
    pcommu->s2cMmapName = _sBusCommuPath + "/" + pcommu->CommuKey + "_s2c.mmap";
    pcommu->s2cMmapSize = _sizeBusCommu;

    //��ʼ�������ڴ�ͨѶ���
    initBusCommu(pcommu);

    _mapBusCommu[pcommu->CommuKey] = pcommu;

    //����ͨѶ������뵽Epoll�¼���
    _pEpollServer->addBusConnection(new BusConnection(this, pcommu));

    return pcommu;
  } catch (Exception &ex) {
    _pEpollServer->error("[TAF]connectBusCommu" + sIdName + "|" + sCommuKey +
                         "|Exception: " + ex.what());
    if (pcommu)
      delete pcommu;
    throw ex;
  }

  return NULL;
}

EpollServer::BindAdapter::BusCommu *
EpollServer::BindAdapter::connectBusCommu(const string &sCommuKey) {
  //��鵱ǰ�󶨶˿��Ƿ�����ʹ�ù����ڴ�ͨ��
  if (_bUseBusCommu == false) {
    _pEpollServer->debug("server config: don't use bus commu, " + sCommuKey);
    return NULL;
  }

  //��ѯ��ǰ�Ѿ�������ͨѶ���
  std::map<std::string, BusCommu *>::iterator it = _mapBusCommu.find(sCommuKey);
  if (it != _mapBusCommu.end()) {
    return it->second;
  }

  BusCommu *pcommu;
  //�ùؼ����ϵĹ����ڴ�ͨ�Ż�û�򿪣����´򿪻����½�һ��
  try {
    pcommu = new BusCommu();

    //��ѯ�Ƿ�����ǰ��������ͨѶ���
    if (File::IsFileExist(_sBusCommuPath + "/" + sCommuKey + "_c2s.mmap")) {
      pcommu->CommuKey = sCommuKey;
    } else {
      _pEpollServer->error(sCommuKey + "_c2s.mmap not exist");
      delete pcommu;
      return NULL;
    }

    //��FIFO�Լ�Mmap
    pcommu->c2sFifoName = _sBusCommuPath + "/" + pcommu->CommuKey + "_c2s.fifo";
    pcommu->c2sMmapName = _sBusCommuPath + "/" + pcommu->CommuKey + "_c2s.mmap";
    pcommu->c2sMmapSize = _sizeBusCommu;
    pcommu->s2cFifoName = _sBusCommuPath + "/" + pcommu->CommuKey + "_s2c.fifo";
    pcommu->s2cMmapName = _sBusCommuPath + "/" + pcommu->CommuKey + "_s2c.mmap";
    pcommu->s2cMmapSize = _sizeBusCommu;

    //��ʼ�������ڴ�ͨѶ���
    std::cout << "begin initBusCommu" << std::endl;
    initBusCommu(pcommu);
    std::cout << "end initBusCommu" << std::endl;
    _mapBusCommu[pcommu->CommuKey] = pcommu;

    //����ͨѶ������뵽Epoll�¼���
    std::cout << "begin addBusConnection" << std::endl;
    _pEpollServer->addBusConnection(new BusConnection(this, pcommu));
    std::cout << "end addBusConnection" << std::endl;

    return pcommu;
  } catch (Exception &ex) {
    _pEpollServer->error("[TAF]connectBusCommu " + sCommuKey +
                         "|Exception: " + ex.what());
    if (pcommu)
      delete pcommu;
  }

  return NULL;
}

////////////////////////////////////////////////////////////////
//
EpollServer::ConnectionList::ConnectionList(EpollServer *pEpollServer)
    : _pEpollServer(pEpollServer), _total(0), _free_size(0), _vConn(NULL),
      _lastTimeoutTime(0), _iConnectionMagic(0) {}

void EpollServer::ConnectionList::init(uint32_t size) {
  _lastTimeoutTime = TimeProvider::GetInstance()->GetNow();

  _total = size;

  _free_size = 0;

  //��ʼ����������
  if (_vConn)
    delete[] _vConn;

  //����total+1���ռ�(�����һ���ռ�, ��һ���ռ���ʵ��Ч)
  _vConn = new list_data[_total + 1];

  _iConnectionMagic = ((uint32_t)_lastTimeoutTime) << 20;

  // free��1��ʼ����, ���ֵΪuid, 0����Ϊ�ܵ���, epollwait����0�ж��Ƿ��ǹܵ���Ϣ
  for (uint32_t i = 1; i <= _total; i++) {
    _vConn[i].first = NULL;

    _free.push_back(i);

    ++_free_size;
  }
}

uint32_t EpollServer::ConnectionList::getUniqId() {
  ThreadLock::Lock lock(*this);

  uint32_t uid = _free.front();

  assert(uid > 0 && uid <= _total);

  _free.pop_front();

  --_free_size;

  return _iConnectionMagic | uid;
}

EpollServer::Connection *EpollServer::ConnectionList::get(uint32_t uid) {
  uint32_t magi = uid & (0xFFFFFFFF << 20);
  uid = uid & (0x7FFFFFFF >> 11);

  if (magi != _iConnectionMagic)
    return NULL;

  return _vConn[uid].first;
}

void EpollServer::ConnectionList::add(Connection *cPtr,
                                        time_t iTimeOutStamp) {
  ThreadLock::Lock lock(*this);

  uint32_t muid = cPtr->getId();
  uint32_t magi = muid & (0xFFFFFFFF << 20);
  uint32_t uid = muid & (0x7FFFFFFF >> 11);

  assert(magi == _iConnectionMagic && uid > 0 && uid <= _total &&
         !_vConn[uid].first);

  _vConn[uid] = std::make_pair(cPtr, _tl.insert(std::make_pair(iTimeOutStamp, uid)));
}

void EpollServer::ConnectionList::refresh(uint32_t uid,
                                            time_t iTimeOutStamp) {
  ThreadLock::Lock lock(*this);

  uint32_t magi = uid & (0xFFFFFFFF << 20);
  uid = uid & (0x7FFFFFFF >> 11);

  assert(magi == _iConnectionMagic && uid > 0 && uid <= _total &&
         _vConn[uid].first);

  if (iTimeOutStamp - _vConn[uid].first->_iLastRefreshTime < 1 ||
      _vConn[uid].first->getType() == Connection::EM_BUS) {
    return;
  }
  _vConn[uid].first->_iLastRefreshTime = iTimeOutStamp;

  //ɾ����ʱ����
  _tl.erase(_vConn[uid].second);

  _vConn[uid].second = _tl.insert(std::make_pair(iTimeOutStamp, uid));
}

void EpollServer::ConnectionList::checkTimeout(time_t iCurTime) {
  //����1s���ܼ��һ��
  if (iCurTime - _lastTimeoutTime < 1) {
    return;
  }

  _lastTimeoutTime = iCurTime;

  ThreadLock::Lock lock(*this);

  multimap<time_t, uint32_t>::iterator it = _tl.begin();

  while (it != _tl.end()) {
    //�Ѿ���鵽��ǰʱ�����, ���������ڼ����
    if (it->first > iCurTime) {
      break;
    }

    uint32_t uid = it->second;

    ++it;

    // udp�ļ����˿�, ��������
    if (_vConn[uid].first->getListenfd() == -1 ||
        _vConn[uid].first->getType() == Connection::EM_BUS) {
      continue;
    }

    //��ʱ�ر�
    _pEpollServer->delConnection(_vConn[uid].first, false);

    //��������ɾ��
    _del(uid);
  }

  if (_pEpollServer->IsEmptyConnCheck()) {
    it = _tl.begin();
    while (it != _tl.end()) {
      uint32_t uid = it->second;

      //�������еĿ�����
      if (_vConn[uid].first->IsEmptyConn()) {
        //��ȡ�����ӵĳ�ʱʱ���
        time_t iEmptyTimeout = (it->first - _vConn[uid].first->getTimeout()) +
                               (_pEpollServer->getEmptyConnTimeout() / 1000);

        //�Ѿ���鵽��ǰʱ�����, ���������ڼ����
        if (iEmptyTimeout > iCurTime) {
          break;
        }

        // udp�ļ����˿�, ��������
        if (_vConn[uid].first->getListenfd() == -1 ||
            _vConn[uid].first->getType() == Connection::EM_BUS) {
          ++it;
          continue;
        }

        //��ʱ�ر�
        _pEpollServer->delConnection(_vConn[uid].first, false);

        //��������ɾ��
        _del(uid);
      }

      ++it;
    }
  }
}

vector<EpollServer::ConnStatus>
EpollServer::ConnectionList::getConnStatus(int lfd) {
  vector<EpollServer::ConnStatus> v;

  ThreadLock::Lock lock(*this);

  for (size_t i = 1; i <= _total; i++) {
    //�ǵ�ǰ�����˿ڵ�����
    if (_vConn[i].first != NULL && _vConn[i].first->getListenfd() == lfd) {
      EpollServer::ConnStatus cs;

      cs.iLastRefreshTime = _vConn[i].first->_iLastRefreshTime;
      cs.ip = _vConn[i].first->getIp();
      cs.port = _vConn[i].first->getPort();
      cs.timeout = _vConn[i].first->getTimeout();
      cs.uid = _vConn[i].first->getId();

      v.push_back(cs);
    }
  }

  return v;
}

void EpollServer::ConnectionList::del(uint32_t uid) {
  ThreadLock::Lock lock(*this);

  uint32_t magi = uid & (0xFFFFFFFF << 20);
  uid = uid & (0x7FFFFFFF >> 11);

  assert(magi == _iConnectionMagic && uid > 0 && uid <= _total &&
         _vConn[uid].first);

  _del(uid);
}

void EpollServer::ConnectionList::_del(uint32_t uid) {
  assert(uid > 0 && uid <= _total && _vConn[uid].first);

  _tl.erase(_vConn[uid].second);

  delete _vConn[uid].first;

  _vConn[uid].first = NULL;

  _free.push_back(uid);

  ++_free_size;
}

size_t EpollServer::ConnectionList::size() {
  ThreadLock::Lock lock(*this);

  return _total - _free_size;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ��������

EpollServer::Connection::Connection(EpollServer::BindAdapter *pBindAdapter,
                                      int lfd, int timeout, int fd,
                                      const string &ip, uint16_t port)
    : _pBindAdapter(pBindAdapter), _uid(0), _lfd(lfd), _timeout(timeout),
      _ip(ip), _port(port), _sendPos(0), _iHeaderLen(0), _bClose(false),
      _iMaxTemQueueSize(100), _enType(EM_TCP), _bEmptyConn(true),
      _pRecvBuffer(NULL), _nRecvBufferSize(DEFAULT_RECV_BUFFERSIZE)

{
  assert(fd != -1);

  _iLastRefreshTime = TimeProvider::GetInstance()->GetNow();

  _sock.Init(fd, true, AF_INET);
}

EpollServer::Connection::Connection(BindAdapter *pBindAdapter, int fd)
    : _pBindAdapter(pBindAdapter), _uid(0), _lfd(-1), _timeout(2), _port(0),
      _sendPos(0), _iHeaderLen(0), _bClose(false), _iMaxTemQueueSize(100),
      _enType(EM_TCP), _bEmptyConn(false) /*udp is always false*/
      ,
      _pRecvBuffer(NULL), _nRecvBufferSize(DEFAULT_RECV_BUFFERSIZE)

{
  _iLastRefreshTime = TimeProvider::GetInstance()->GetNow();

  _sock.Init(fd, false, AF_INET);
}

EpollServer::Connection::Connection(BindAdapter *pBindAdapter)
    : _pBindAdapter(pBindAdapter), _uid(0), _lfd(-1), _timeout(0), _port(0),
      _sendPos(0), _iHeaderLen(0), _bClose(false), _iMaxTemQueueSize(100),
      _enType(EM_TCP), _bEmptyConn(false) /*udp is always false*/
      ,
      _pRecvBuffer(NULL), _nRecvBufferSize(DEFAULT_RECV_BUFFERSIZE)

{
  _iLastRefreshTime = TimeProvider::GetInstance()->GetNow();
}
EpollServer::Connection::~Connection() {
  if (_pRecvBuffer) {
    delete _pRecvBuffer;
    _pRecvBuffer = NULL;
  }

  if (_lfd != -1) {
    assert(!_sock.IsValid());
  }
}

void EpollServer::Connection::close() {
  if (_lfd != -1) {
    if (_sock.IsValid()) {
      _sock.Close();
    }
  }
}

void EpollServer::Connection::insertRecvQueue(
    RecvQueue::QueueType &vRecvData) {
  if (!vRecvData.empty()) {
    //��������ѳ���  ���ݷ��ڶ���ͷ��
    if (_pBindAdapter->isOverload()) {
      RecvQueue::QueueType::iterator it = vRecvData.begin();

      RecvQueue::QueueType::iterator itEnd = vRecvData.end();

      while (it != itEnd) {
        (*it)->isOverload = true;

        ++it;
      }
      _pBindAdapter->insertRecvQueue(vRecvData, false);
    } else {
      _pBindAdapter->insertRecvQueue(vRecvData);
    }
  }
}

int EpollServer::Connection::parseProtocol(RecvQueue::QueueType &o) {
  try {
    while (true) {
      //��Ҫ�����װ���ͷ
      if (_iHeaderLen > 0) {
        if (_recvbuffer.length() >= (unsigned)_iHeaderLen) {
          string header = _recvbuffer.substr(0, _iHeaderLen);
          _pBindAdapter->getHeaderFilterFunctor()(
              (int)(EpollServer::PACKET_FULL), header);
          _recvbuffer = _recvbuffer.substr(_iHeaderLen);
          _iHeaderLen = 0;
        } else {
          _pBindAdapter->getHeaderFilterFunctor()(
              (int)(EpollServer::PACKET_LESS), _recvbuffer);
          _iHeaderLen -= _recvbuffer.length();
          _recvbuffer = "";
          break;
        }
      }

      string ro;

      int b = _pBindAdapter->getProtocol()(_recvbuffer, ro);

      if (b == EpollServer::PACKET_LESS) {
        //������ȫ
        break;
      } else if (b == EpollServer::PACKET_FULL) {
        RecvData *recv = new RecvData();
        recv->buffer = ro;
        recv->ip = _ip;
        recv->port = _port;
        recv->recvTimeStamp = TimeProvider::GetInstance()->GetNow();
        recv->uid = getId();
        recv->isOverload = false;
        recv->isClosed = false;

        //�յ������İ�����
        this->_bEmptyConn = false;

        //�յ�������
        o.push_back(recv);

        if ((int)o.size() > _iMaxTemQueueSize) {
          insertRecvQueue(o);
          o.clear();
        }

        if (_recvbuffer.empty()) {
          break;
        }
      } else {
        _pBindAdapter->getEpollServer()->error(
            "recv [" + _ip + ":" + Common::tostr(_port) + "],packet error.");
        return -1; //Э���������
      }
    }
  } catch (std::exception &ex) {
    _pBindAdapter->getEpollServer()->error("recv protocol error:" +
                                           string(ex.what()));
    return -1;
  } catch (...) {
    _pBindAdapter->getEpollServer()->error("recv protocol error");
    return -1;
  }

  return o.size();
}

int EpollServer::Connection::recv(RecvQueue::QueueType &o) {
  o.clear();

  char buffer[8192] = "\0";

  while (true) {
    int iBytesReceived = 0;

    if (_lfd == -1) {
      if (_pRecvBuffer) {
        iBytesReceived = _sock.RecvFrom((void *)_pRecvBuffer, _nRecvBufferSize,
                                        _ip, _port, 0);
      } else {
        iBytesReceived =
            _sock.RecvFrom((void *)buffer, sizeof(buffer), _ip, _port, 0);
      }
    } else {
      iBytesReceived = ::read(_sock.GetFd(), (void *)buffer, sizeof(buffer));
    }

    if (iBytesReceived < 0) {
      if (errno == EAGAIN) {
        //û��������
        break;
      } else {
        //�ͻ��������ر�
        _pBindAdapter->getEpollServer()->debug("recv [" + _ip + ":" +
                                               Common::tostr(_port) +
                                               "] close connection");
        return -1;
      }
    } else if (iBytesReceived == 0) {
      //�ͻ��������ر�
      _pBindAdapter->getEpollServer()->debug(
          "recv [" + _ip + ":" + Common::tostr(_port) + "] close connection");
      return -1;
    }

    //������յ�����
    if (_lfd == -1) {
      if (_pRecvBuffer) {
        _recvbuffer.append(_pRecvBuffer, iBytesReceived);
      } else {
        _recvbuffer.append(buffer, iBytesReceived);
      }
    } else {
      _recvbuffer.append(buffer, iBytesReceived);
    }

    // UDPЭ��
    if (_lfd == -1) {
      if (_pBindAdapter->isIpAllow(_ip) == true) {
        parseProtocol(o);
      } else {
        // udp ip��Ȩ��
        _pBindAdapter->getEpollServer()->debug(
            "accept [" + _ip + ":" + Common::tostr(_port) + "] [" +
            Common::tostr(_lfd) + "] not allowed");
      }
      _recvbuffer = "";
    } else {
      //���յ����ݲ�����buffer,û��������(���������,�ں˻���֪ͨ��)
      if ((size_t)iBytesReceived < sizeof(buffer)) {
        break;
      }
      //�ַ���̫��ʱsubstr���ܻἱ���½�
      if (_recvbuffer.length() > 8192) {
        parseProtocol(o);
      }
    }
  }

  if (_lfd != -1) {
    return parseProtocol(o);
  }

  return o.size();
}

int EpollServer::Connection::send(const string &buffer, const string &ip,
                                    uint16_t port) {
  if (_lfd == -1) {
    int iRet = _sock.SendTo((const void *)buffer.c_str(), buffer.length(), ip,
                            port, 0);
    if (iRet < 0) {
      _pBindAdapter->getEpollServer()->error(
          "[EpollServer::Connection] send [" + _ip + ":" +
          Common::tostr(_port) + "] error");
      return -1;
    }
    return 0;
  }
  _sendbuffer += buffer;

  size_t pos = 0;
  size_t sendLen = _sendbuffer.length() - _sendPos;

  const char *sendBegin = _sendbuffer.c_str() + _sendPos;

  while (pos < sendLen) {
    int iBytesSent = 0;

    iBytesSent =
        write(_sock.GetFd(), (const void *)(sendBegin + pos), sendLen - pos);

    if (iBytesSent < 0) {
      if (errno == EAGAIN) {
        break;
      } else {
        _pBindAdapter->getEpollServer()->debug("send [" + _ip + ":" +
                                               Common::tostr(_port) +
                                               "] close connection by peer.");
        return -1;
      }
    }

    pos += iBytesSent;

    //���͵�����С����Ҫ���͵�,break, �ں˻���֪ͨ���
    if (pos < sendLen) {
      break;
    }
  }

  if (pos > 0) {
    if (_sendbuffer.length() > 8192) {
      _sendbuffer = _sendbuffer.substr(_sendPos + pos);
      _sendPos = 0;
    } else {
      _sendPos += pos;
    }
  }

  //��Ҫ�ر�����
  if (_bClose && ((_sendbuffer.length() - _sendPos) == 0)) {
    _pBindAdapter->getEpollServer()->debug("send [" + _ip + ":" +
                                           Common::tostr(_port) +
                                           "] close connection by user.");
    _sendbuffer.clear();
    _sendPos = 0;
    return -1;
  }

  return 0;
}

int EpollServer::Connection::send() {
  if (_sendbuffer.length() == 0)
    return 0;

  //    assert(_lfd != -1);

  return send("", _ip, _port);
}
bool EpollServer::Connection::setRecvBuffer(size_t nSize) {
  // only udp type needs to malloc
  if (_lfd == -1 && !_pRecvBuffer) {
    _nRecvBufferSize = nSize;

    _pRecvBuffer = new char[_nRecvBufferSize];
    if (!_pRecvBuffer) {
      throw Exception("adapter '" + _pBindAdapter->getName() +
                        "' malloc udp receive buffer fail");
    }
  }
  return true;
}

/**************************************************************************************************
 * �����ڴ�ͨѶ���������
 *
 */
EpollServer::BusConnection::BusConnection(
    EpollServer::BindAdapter *pBindAdapter,
    EpollServer::BindAdapter::BusCommu *pcommu)
    : Connection(pBindAdapter), _pcommu(pcommu) {
  _enType = EM_BUS;
}

EpollServer::BusConnection::~BusConnection() {}

int EpollServer::BusConnection::send(const string &buffer, const string &ip,
                                       uint16_t port) {
  /*try
  {
      //���д�ܵ���û�д򿪣���Ҫ���´�
      if (_pcommu->s2cFifo.fd() < 0)
      {
          _pcommu->s2cFifo.Open(_pcommu->s2cFifoName, Fifo::kWrite);
      }

              list<ResponsePacket> done;
              ProxyProtocol::tafResponse(buffer.c_str(), buffer.length(), done);
              string sid;
              for(list<ResponsePacket>::iterator it = done.begin(); it !=
  done.end(); ++it)
              {
                      sid += Common::tostr(it->iRequestId) + " ";
              }

      if(!_pcommu->s2cMemQueue.push(buffer))
              {
                      _pBindAdapter->getEpollServer()->error(string("[TAF][BusConnection
  send] push queue error, maybe queue full"));
              }
      _pcommu->s2cFifo.write(" ", 1);
  }
  catch (Exception & ex)
  {
      _pBindAdapter->getEpollServer()->error(string("[TAF][BusConnection
  send]|") + ex.what());
  }*/

  return 0;
}

int EpollServer::BusConnection::recv(RecvQueue::QueueType &o) {
  o.clear();

  char szBuff[2048];
  bool bClose = false;
  for (; true;) {
    memset(szBuff, 0, sizeof(szBuff));

    int iLen = _pcommu->c2sFifo.Read(szBuff, sizeof(szBuff));

    if (iLen < 0) {
      bClose = errno == EAGAIN ? false : true;

      if (bClose) {
        std::ostringstream os;
        os << __FILE__ << "|" << __LINE__ << "|recv (" << _pcommu->c2sFifoName
           << ")|EN:" << errno << "|ES:" << strerror(errno) << std::endl;
        _pBindAdapter->getEpollServer()->debug(os.str());
      }
      break;
    } else if (iLen == 0) {
      bClose = false;
      break;
    }
  }

  while (true) {
    std::string sBuff;
    if (!_pcommu->c2sMemQueue.Pop(sBuff)) {
      break;
    }
    //������յ�����
    _recvbuffer.append(sBuff);

    if (_recvbuffer.length() > 8192) {
      parseProtocol(o);
    }
  }
  parseProtocol(o);

  return o.size();
}
//////////////////////////////////////////////////////////////////////////////////////////////////////////////
//
EpollServer::EpollServer()
    : _bTerminate(false), _handleStarted(false), _createEpoll(false),
      _list(this), _pLocalLogger(NULL), _bEmptyConnAttackCheck(false),
      _iEmptyCheckTimeout(MIN_EMPTY_CONN_TIMEOUT),
      _nUdpRecvBufferSize(DEFAULT_RECV_BUFFERSIZE) {
  _shutdown.CreateSocket();

  _notify.CreateSocket();
}

EpollServer::~EpollServer() {
  map<int, BindAdapterPtr>::iterator it = _listeners.begin();

  while (it != _listeners.end()) {
    ::close(it->first);

    ++it;
  }
  _listeners.clear();
}

map<int, EpollServer::BindAdapterPtr> EpollServer::getListenSocketInfo() {
  return _listeners;
}

void EpollServer::debug(const string &s) {
  if (_pLocalLogger) {
    _pLocalLogger->debug() << "[TAF]" << s << std::endl;
  }
}

void EpollServer::info(const string &s) {
  if (_pLocalLogger) {
    _pLocalLogger->info() << "[TAF]" << s << std::endl;
  }
}

void EpollServer::error(const string &s) {
  if (_pLocalLogger) {
    _pLocalLogger->error() << "[TAF]" << s << std::endl;
  }
}

void EpollServer::EnAntiEmptyConnAttack(bool bEnable) {
  _bEmptyConnAttackCheck = bEnable;
}

void EpollServer::setEmptyConnTimeout(int timeout) {
  _iEmptyCheckTimeout =
      (timeout >= MIN_EMPTY_CONN_TIMEOUT) ? timeout : MIN_EMPTY_CONN_TIMEOUT;
}

void EpollServer::setUdpRecvBufferSize(size_t nSize) {
  _nUdpRecvBufferSize = (nSize >= 8192 && nSize <= DEFAULT_RECV_BUFFERSIZE)
                            ? nSize
                            : DEFAULT_RECV_BUFFERSIZE;
}

bool EpollServer::IsEmptyConnCheck() const { return _bEmptyConnAttackCheck; }

int EpollServer::getEmptyConnTimeout() const { return _iEmptyCheckTimeout; }

int EpollServer::bind(BindAdapterPtr &lsPtr) {
  map<int, BindAdapterPtr>::iterator it = _listeners.begin();

  while (it != _listeners.end()) {
    if (it->second->getName() == lsPtr->getName()) {
      throw Exception("Bind name '" + lsPtr->getName() + "' conflicts.");
    }
    ++it;
  }

  const Endpoint &ep = lsPtr->getEndpoint();

  Socket &s = lsPtr->getSocket();

  bind(ep, s);

  _listeners[s.GetFd()] = lsPtr;

  return s.GetFd();
}

EpollServer::BindAdapterPtr
EpollServer::getBindAdapter(const string &sName) {
  map<int, BindAdapterPtr>::iterator it = _listeners.begin();

  while (it != _listeners.end()) {
    if (it->second->getName() == sName) {
      return it->second;
    }

    ++it;
  }
  return BindAdapterPtr();
}

void EpollServer::bind(const Endpoint &ep, Socket &s) {
  int type = ep.IsUnixLocal() ? AF_LOCAL : AF_INET;

  if (ep.IsTcp()) {
    s.CreateSocket(SOCK_STREAM, type);
  } else {
    s.CreateSocket(SOCK_DGRAM, type);
  }

  //��������qos��dscp��־
  if (0 != ep.GetQos()) {
    int iQos = ep.GetQos();
    s.SetSockOpt(IP_TOS, &iQos, sizeof(iQos), IPPROTO_IP);
  }

  if (ep.IsUnixLocal()) {
    s.Bind(ep.GetHost().c_str());
  } else {
    s.Bind(ep.GetHost(), ep.GetPort());
  }

  if (ep.IsTcp() && !ep.IsUnixLocal()) {
    s.Listen(1024);
    s.SetKeepAlive();
    s.SetTcpNoDelay();
    //��Ҫ����close wait����http����ذ������ر����ӻ�������
    s.SetNoCloseWait();
  }

  s.SetBlock(false);
}

void EpollServer::startHandle() {
  if (!_handleStarted) {
    _handleStarted = true;

    map<string, HandleGroupPtr>::iterator it;

    for (it = _handleGroups.begin(); it != _handleGroups.end(); ++it) {
      vector<HandlePtr> &hds = it->second->handles;

      for (uint32_t i = 0; i < hds.size(); ++i) {
        if (!hds[i]->IsAlive()) {
          hds[i]->Start();
        }
      }
    }
  }
}

void EpollServer::stopThread() {
  map<string, HandleGroupPtr>::iterator it;

  for (it = _handleGroups.begin(); it != _handleGroups.end(); ++it) {
    {
      ThreadLock::Lock lock(it->second->monitor);

      it->second->monitor.notifyAll();
    }
    vector<HandlePtr> &hds = it->second->handles;

    for (uint32_t i = 0; i < hds.size(); ++i) {
      if (hds[i]->IsAlive()) {
        hds[i]->GetThreadControl().Join();
      }
    }
  }
}

void EpollServer::createEpoll() {
  if (!_createEpoll) {
    _createEpoll = true;
    //����epoll
    _epoller.Create(10240);

    _epoller.Add(_shutdown.GetFd(), H64(ET_CLOSE), EPOLLIN);
    _epoller.Add(_notify.GetFd(), H64(ET_NOTIFY), EPOLLIN);

    size_t maxAllConn = 0;
    bool hasUdp = false;

    //����socket
    map<int, BindAdapterPtr>::iterator it = _listeners.begin();

    while (it != _listeners.end()) {
      if (it->second->getEndpoint().IsTcp()) {
        //��ȡ���������
        maxAllConn += it->second->getMaxConns();

        _epoller.Add(it->first, H64(ET_LISTEN) | it->first, EPOLLIN);
      } else {
        maxAllConn++;
        hasUdp = true;
      }

      ++it;
    }

    //��ʼ�����ӹ�������
    _list.init(maxAllConn);

    if (hasUdp) {
      //����socket
      map<int, BindAdapterPtr>::iterator it = _listeners.begin();

      while (it != _listeners.end()) {
        if (!it->second->getEndpoint().IsTcp()) {
          Connection *cPtr = new Connection(it->second.Get(), it->first);
          // udp�������buffer
          cPtr->setRecvBuffer(_nUdpRecvBufferSize);

          addUdpConnection(cPtr);
        }

        ++it;
      }
    }
  }
}

void EpollServer::terminate() {
  _bTerminate = true;

  //֪ͨ�����ѹ���
  _sbuffer.NotifyAll();

  //֪ͨepoll��Ӧ, �ر�����
  _epoller.Modify(_shutdown.GetFd(), H64(ET_CLOSE), EPOLLOUT);
}

bool EpollServer::accept(int fd) {
  struct sockaddr_in stSockAddr;

  socklen_t iSockAddrSize = sizeof(sockaddr_in);

  Socket cs;

  cs.SetOwner(false);

  //��������
  Socket s;

  s.Init(fd, false, AF_INET);

  int iRetCode = s.Accept(cs, (struct sockaddr *)&stSockAddr, iSockAddrSize);

  if (iRetCode > 0) {
    string ip;

    uint16_t port;

    char sAddr[INET_ADDRSTRLEN] = "\0";

    struct sockaddr_in *p = (struct sockaddr_in *)&stSockAddr;

    inet_ntop(AF_INET, &p->sin_addr, sAddr, sizeof(sAddr));

    ip = sAddr;
    port = ntohs(p->sin_port);

    debug("accept [" + ip + ":" + Common::tostr(port) + "] [" +
          Common::tostr(cs.GetFd()) + "] incomming");

    if (!_listeners[fd]->isIpAllow(ip)) {
      debug("accept [" + ip + ":" + Common::tostr(port) + "] [" +
            Common::tostr(cs.GetFd()) + "] not allowed");

      cs.Close();

      return true;
    }

    if (_listeners[fd]->isLimitMaxConnection()) {
      cs.Close();

      debug("accept [" + ip + ":" + Common::tostr(port) + "][" +
            Common::tostr(cs.GetFd()) + "] beyond max connection:" +
            Common::tostr(_listeners[fd]->getMaxConns()));

      return true;
    }

    cs.SetBlock(false);
    cs.SetKeepAlive();
    cs.SetTcpNoDelay();
    cs.SetCloseWaitDefault();

    //��������qos��dscp��־
    if (0 != _listeners[fd]->getEndpoint().GetQos()) {
      int iQos = _listeners[fd]->getEndpoint().GetQos();
      cs.SetSockOpt(IP_TOS, &iQos, sizeof(iQos), IPPROTO_IP);
      info("SetSockOpt [" + ip + ":" + Common::tostr(port) + "][" +
           Common::tostr(cs.GetFd()) +
           "] Listen server qos is:" + Common::tostr(iQos));
    }

    int timeout = _listeners[fd]->getEndpoint().GetTimeout() / 1000;

    Connection *cPtr =
        new Connection(_listeners[fd].Get(), fd, (timeout < 2 ? 2 : timeout),
                       cs.GetFd(), ip, port);

    addTcpConnection(cPtr);

    //���������׸����ݰ���ͷ
    cPtr->setHeaderFilterLen(_listeners[fd]->getHeaderFilterLen());

    return true;
  } else {
    //ֱ������EAGAIN�Ų�����accept
    if (errno == EAGAIN) {
      return false;
    }

    return true;
  }
  return true;
}

void EpollServer::addTcpConnection(EpollServer::Connection *cPtr) {
  uint32_t uid = _list.getUniqId();

  cPtr->init(uid);

  _list.add(cPtr, cPtr->getTimeout() + TimeProvider::GetInstance()->GetNow());

  cPtr->getBindAdapter()->increaseNowConnection();

  //ע��epoll add����������, ������ܵ���ִ����, �ŵ����������
  _epoller.Add(cPtr->getfd(), cPtr->getId(), EPOLLIN | EPOLLOUT);
}

void EpollServer::addUdpConnection(EpollServer::Connection *cPtr) {
  uint32_t uid = _list.getUniqId();

  cPtr->init(uid);

  _list.add(cPtr, cPtr->getTimeout() + TimeProvider::GetInstance()->GetNow());

  _epoller.Add(cPtr->getfd(), cPtr->getId(), EPOLLIN | EPOLLOUT);
}

void EpollServer::addBusConnection(EpollServer::Connection *cPtr) {
  assert(cPtr->getType() == Connection::EM_BUS);

  uint32_t uid = _list.getUniqId();

  cPtr->init(uid);

  _list.add(cPtr, cPtr->getTimeout() + TimeProvider::GetInstance()->GetNow());

  _epoller.Add(cPtr->getfd(), cPtr->getId(), EPOLLIN);
}
vector<EpollServer::ConnStatus> EpollServer::getConnStatus(int lfd) {
  return _list.getConnStatus(lfd);
}

void EpollServer::delConnection(EpollServer::Connection *cPtr,
                                  bool bEraseList) {
  //����ǹ����ڴ�ͨѶ����ر���,�ٴδ򿪼�������
  if (cPtr->getType() == Connection::EM_BUS) {
    BindAdapter *padapter = cPtr->getBindAdapter();
    BindAdapter::BusCommu *pcommu = ((BusConnection *)cPtr)->getBusCommu();

    _epoller.Delete(cPtr->getfd(), cPtr->getId(), 0);

    _list.del(cPtr->getId());

    padapter->rstBusConnection(pcommu);

    return;
  }
  //�����TCP�����Ӳ������Ĺر�����
  if (cPtr->getListenfd() != -1) {
    // false�����,�ǳ�ʱ������ɾ��
    if (!bEraseList) {
      info("timeout [" + cPtr->getIp() + ":" +
           Common::tostr(cPtr->getPort()) + "] del from list");
    }

    uint32_t uid = cPtr->getId();

    //����һ��RecvData��֪ͨҵ������ӵĹر��¼�

    RecvData *recv = new RecvData();
    recv->adapter = cPtr->getBindAdapter();
    recv->uid = uid;
    recv->ip = cPtr->getIp();
    recv->port = cPtr->getPort();
    recv->isClosed = true;
    recv->isOverload = false;
    recv->recvTimeStamp = TimeProvider::GetInstance()->GetNow();

    RecvQueue::QueueType vRecvData;

    vRecvData.push_back(recv);

    cPtr->getBindAdapter()->insertRecvQueue(vRecvData);

    cPtr->getBindAdapter()->decreaseNowConnection();

    //��epollerɾ���������close֮ǰ, ��������socketʱ��������
    _epoller.Delete(cPtr->getfd(), uid, 0);

    cPtr->close();

    //���ڳ�ʱ���, ��������ԭ��,
    //�����ﲻ��������ɾ��
    if (bEraseList) {
      _list.del(uid);
    }
  }
}

int EpollServer::sendBuffer(EpollServer::Connection *cPtr,
                              const string &buffer, const string &ip,
                              uint16_t port) {
  return cPtr->send(buffer, ip, port);
}

int EpollServer::sendBuffer(EpollServer::Connection *cPtr) {
  return cPtr->send();
}

int EpollServer::recvBuffer(EpollServer::Connection *cPtr,
                              RecvQueue::QueueType &v) {
  return cPtr->recv(v);
}

void EpollServer::close(uint32_t uid) {
  SendData *send = new SendData();

  send->uid = uid;

  send->cmd = 'c';

  _sbuffer.PushBack(send);

  //֪ͨepoll��Ӧ, �ر�����
  _epoller.Modify(_notify.GetFd(), H64(ET_NOTIFY), EPOLLOUT);
}

void EpollServer::send(uint32_t uid, const string &s, const string &ip,
                         uint16_t port) {
  if (_bTerminate) {
    return;
  }

  SendData *send = new SendData();

  send->uid = uid;

  send->cmd = 's';

  send->buffer = s;

  send->ip = ip;

  send->port = port;

  _sbuffer.PushBack(send);

  //֪ͨepoll��Ӧ, ������Ҫ����
  _epoller.Modify(_notify.GetFd(), H64(ET_NOTIFY), EPOLLOUT);
}

void EpollServer::processPipe() {
  SendQueue::QueueType deSendData;

  _sbuffer.Swap(deSendData);

  SendQueue::QueueType::iterator it = deSendData.begin();

  SendQueue::QueueType::iterator itEnd = deSendData.end();

  while (it != itEnd) {
    switch ((*it)->cmd) {
    case 'c': {
      Connection *cPtr = getConnectionPtr((*it)->uid);

      if (cPtr) {
        if (cPtr->setClose()) {
          delConnection(cPtr);
        }
      }
      break;
    }
    case 's': {
      Connection *cPtr = getConnectionPtr((*it)->uid);

      if (cPtr) {
        int ret = sendBuffer(cPtr, (*it)->buffer, (*it)->ip, (*it)->port);

        if (ret < 0) {
          delConnection(cPtr);
        }
      }
      break;
    }
    default:
      assert(false);
    }
    delete (*it);
    ++it;
  }
}

void EpollServer::processNet(const epoll_event &ev) {
  uint32_t uid = ev.data.u64;

  Connection *cPtr = getConnectionPtr(uid);

  if (!cPtr) {
    debug("NetThread::processNet connection[" + Common::tostr(uid) +
          "] not exists.");
    return;
  }

  if ((ev.events & EPOLLERR || ev.events & EPOLLHUP) &&
      cPtr->getType() != Connection::EM_BUS) {
    delConnection(cPtr);

    return;
  }

  if (ev.events & EPOLLIN) //��������Ҫ��ȡ
  {
    RecvQueue::QueueType vRecvData;

    int ret = recvBuffer(cPtr, vRecvData);

    if (ret < 0) {
      delConnection(cPtr);

      return;
    }

    if (!vRecvData.empty()) {
      cPtr->insertRecvQueue(vRecvData);
    }
  }

  if (ev.events & EPOLLOUT) //��������Ҫ����
  {
    int ret = sendBuffer(cPtr);

    if (ret < 0) {
      delConnection(cPtr);

      return;
    }
  }

  _list.refresh(uid,
                cPtr->getTimeout() + TimeProvider::GetInstance()->GetNow());
}

void EpollServer::waitForShutdown() {
  startHandle();

  createEpoll();

  //ѭ��������·��������
  while (!_bTerminate) {
    _list.checkTimeout(TimeProvider::GetInstance()->GetNow());

    int iEvNum = _epoller.Wait(2000);

    for (int i = 0; i < iEvNum; ++i) {
      try {
        const epoll_event &ev = _epoller.GetEvent(i);

        uint32_t h = ev.data.u64 >> 32;

        switch (h) {
        case ET_LISTEN: {
          //�����˿�������
          map<int, BindAdapterPtr>::const_iterator it =
              _listeners.find(ev.data.u64);
          if (it != _listeners.end()) {
            if (ev.events & EPOLLIN) {
              bool ret;
              do {
                ret = accept(ev.data.u64);
              } while (ret);
            }
          }
        } break;
        case ET_CLOSE:
          //�ر�����
          break;
        case ET_NOTIFY:
          //����֪ͨ
          processPipe();
          break;
        case ET_NET:
          //��������
          processNet(ev);
          break;
        default:
          assert(true);
        }
      } catch (std::exception &ex) {
        error("waitForShutdown exception:" + string(ex.what()));
      }
    }
  }
  stopThread();
}
////////////////////////////////////////////////////////////////////////////////////
} // namespace tinylib
