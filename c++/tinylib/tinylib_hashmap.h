#pragma once

#include "tinylib_exception.h"
#include "tinylib_pack.h"
#include "tinylib_functor.h"
#include "tinylib_hash_fun.h"
#include "tinylib_mem_chunk.h"
#include "tinylib_mem_vector.h"
#include <cassert>
#include <iostream>
#include <memory>
#include <vector>

namespace tinylib {
/////////////////////////////////////////////////
/**
 * @file tc_hashmap.h
 * @brief hashmap��
 * @author  jarodruan@tencent.com,joeyzhong@tencent.com
 */
/////////////////////////////////////////////////
/**
 * @brief Hash map�쳣��
 */
struct HashMapException : public Exception {
  HashMapException(const std::string &buffer) : Exception(buffer) {}
  HashMapException(const std::string &buffer, int err)
      : Exception(buffer, err) {}
};

////////////////////////////////////////////////////////////////////////////////////
/**
 * @brief �����ڴ��hashmap, ���в�����Ҫ�Լ�����
 *
 *�ڴ�hashmap����Ҫֱ��ʹ�ø��࣬ͨ��jmem�����ʹ��.
 *
 *��hashmapͨ��MemMultiChunkAllocator������ռ䣬֧�ֲ�ͬ��С���ڴ��ķ��䣻
 *
 *֧���ڴ�͹����ڴ�,�Խӿڵ����в�������Ҫ����,*�ڲ�������������֧�����ݻ�д��
 *
 *�����ݳ���һ�����ݿ�ʱ�����ƴ�Ӷ�����ݿ飻
 *
 *Setʱ�����ݿ����꣬�Զ���̭�ʱ��û�з��ʵ����ݣ�Ҳ���Բ���̭��ֱ�ӷ��ش���
 *
 *֧��dump���ļ�������ļ�load��
 */
class HashMap {
public:
  struct HashMapIterator;
  struct HashMapLockIterator;

  /**
 * @brief ��������
   */
  struct BlockData {
 std::string _key; /*Key*/
 std::string _value; /*value*/
 bool _dirty; /**/
 time_t _synct; /*sync time, */
    BlockData() : _dirty(false), _synct(0) {}
  };

  ///////////////////////////////////////////////////////////////////////////////////
  /**
 * @brief �ڴ����ݿ�,��ȡ�ʹ������
   */
  class Block {
  public:
    /**
 * @brief block����ͷ
     */
    struct tagBlockHead {
 uint32_t _iSize; /*block*/
 uint32_t _iIndex; /*hash*/
 size_t _iBlockNext; /*Block,tagBlockHead, 0*/
 size_t _iBlockPrev; /*Block,tagBlockHead, 0*/
 size_t _iSetNext; /*SetBlock*/
 size_t _iSetPrev; /*SetBlock*/
 size_t _iGetNext; /*GetBlock*/
 size_t _iGetPrev; /*GetBlock*/
 time_t _iSyncTime; /**/
 bool _bDirty; /**/
 bool _bOnlyKey; /*key, */
 bool _bNextChunk; /*chunk*/
      union {
        size_t
 _iNextChunk; /*Chunk, _bNextChunk=true, tagChunkHead*/
 size_t _iDataLen; /*, _bNextChunk=false*/
      };
 char _cData[0]; /**/
    } __attribute__((packed));

    /**
 * @brief ��ͷ����block, ��Ϊchunk
     */
    struct tagChunkHead {
 uint32_t _iSize; /*block*/
 bool _bNextChunk; /*chunk*/
      union {
 size_t _iNextChunk; /*, _bNextChunk=true, tagChunkHead*/
 size_t _iDataLen; /*, _bNextChunk=false*/
      };
 char _cData[0]; /**/
    } __attribute__((packed));

    /**
 * @brief ���캯��
     * @param Map
 * @param iAddr ��ǰMemBlock�ĵ�ַ
     */
    Block(HashMap *pMap, size_t iAddr) : _pMap(pMap), _iHead(iAddr) {}

    /**
     * @brief copy
     * @param mb
     */
    Block(const Block &mb) : _pMap(mb._pMap), _iHead(mb._iHead) {}

    /**
     *
     * @param mb
     *
     * @return Block&
     */
    Block &operator=(const Block &mb) {
      _iHead = mb._iHead;
      _pMap = mb._pMap;
      return (*this);
    }

    /**
     *
     * @param mb
     *
     * @return bool
     */
    bool operator==(const Block &mb) const {
      return _iHead == mb._iHead && _pMap == mb._pMap;
    }

    /**
     *
     * @param mb
     *
     * @return bool
     */
    bool operator!=(const Block &mb) const {
      return _iHead != mb._iHead || _pMap != mb._pMap;
    }

    /**
 * ��ȡblockͷ���Ե�ַ
     * @param iAddr
     *
     * @return tagChunkHead*
     */
    tagBlockHead *getBlockHead(size_t iAddr) {
      return ((tagBlockHead *)_pMap->getAbsolute(iAddr));
    }

    /**
 * ��ȡMemBlockͷ��ַ
     *
     * @return void*
     */
    tagBlockHead *getBlockHead() { return getBlockHead(_iHead); }

    /**
 * ͷ��
     *
     * @return size_t
     */
    size_t getHead() { return _iHead; }

    /**
 * @brief ��ǰͰ�������һ��block��ͷ��
     *
     * @return size_t
     */
    size_t getLastBlockHead();

    /**
 * @brief ����Getʱ��
     *
     * @return time_t
     */
    time_t getSyncTime() { return getBlockHead()->_iSyncTime; }

    /**
 * @brief ���û�дʱ��
     * @param iSyncTime
     */
    void setSyncTime(time_t iSyncTime) {
      getBlockHead()->_iSyncTime = iSyncTime;
    }

    /**
 * @brief ��ȡBlock�е�����
     *
     * @return int
 * HashMap::RT_OK, ����, �����쳣
 * HashMap::RT_ONLY_KEY, ֻ��Key
 * �����쳣
     */
    int getBlockData(HashMap::BlockData &data);

    /**
 * @brief ��ȡ����
     * @param pData
     * @param iDatalen
     * @return int,
 * HashMap::RT_OK, ����
 * �����쳣
     */
    int get(void *pData, size_t &iDataLen);

    /**
 * @brief ��ȡ����
     * @param s
     * @return int
 * HashMap::RT_OK, ����
 * �����쳣
     */
    int get(std::string &s);

    /**
 * @brief ��������
     * @param pData
     * @param iDatalen
 * @param vtData, ��̭������
     */
    int set(const void *pData, size_t iDataLen, bool bOnlyKey,
            std::vector<HashMap::BlockData> &vtData);

    /**
 * @brief �Ƿ���������
     *
     * @return bool
     */
    bool isDirty() { return getBlockHead()->_bDirty; }

    /**
 * @brief ��������
     * @param b
     */
    void setDirty(bool b);

    /**
 * @brief �Ƿ�ֻ��key
     *
     * @return bool
     */
    bool isOnlyKey() { return getBlockHead()->_bOnlyKey; }

    /**
 * @brief ��ǰԪ���ƶ�����һ��block
 * @return true, �Ƶ���һ��block��, false, û����һ��block
     *
     */
    bool nextBlock();

    /**
 * @brief ��ǰԪ���ƶ�����һ��block
 * @return true, �Ƶ���һ��block��, false, û����һ��block
     *
     */
    bool prevBlock();

    /**
 * @brief �ͷ�block�����пռ�
     */
    void deallocate();

    /**
 * @brief ��blockʱ���øú���,����һ���µ�block
 * @param index, hash����
 * @param iAllocSize, �ڴ��С
     */
    void makeNew(size_t index, size_t iAllocSize);

    /**
 * @brief ��Block������ɾ����ǰBlock,ֻ��Block��Ч,
 * 	 ��Chunk����Ч��
     * @return
     */
    void erase();

    /**
 * @brief ˢ��set����, ����Set����ͷ��
     */
    void refreshSetList();

    /**
 * @brief ˢ��get����, ����Get����ͷ��
     */
    void refreshGetList();

  protected:
    /**
 * @brief ��ȡChunkͷ���Ե�ַ
     *
     * @return tagChunkHead*
     */
    tagChunkHead *getChunkHead() { return getChunkHead(_iHead); }

    /**
 * @brief ��ȡchunkͷ���Ե�ַ
     * @param iAddr
     *
     * @return tagChunkHead*
     */
    tagChunkHead *getChunkHead(size_t iAddr) {
      return ((tagChunkHead *)_pMap->getAbsolute(iAddr));
    }

    /**
 * @brief �ӵ�ǰ��chunk��ʼ�ͷ�
 * @param iChunk �ͷŵ�ַ
     */
    void deallocate(size_t iChunk);

    /**
 * @brief ���������������, ��������chunk,
 * ��Ӱ��ԭ������
 * ʹ�����ӵ�����������iDataLen,�ͷŶ����chunk
     * @param iDataLen
     *
     * @return int,
     */
    int allocate(size_t iDataLen, std::vector<HashMap::BlockData> &vtData);

    /**
 * @brief �ҽ�chunk, ���core��ҽ�ʧ��, ��֤�ڴ�黹������
     * @param pChunk
     * @param chunks
     *
     * @return int
     */
    int joinChunk(tagChunkHead *pChunk, const std::vector<size_t> chunks);

    /**
 * @brief ����n��chunk��ַ,
 * 	 ע���ͷ��ڴ��ʱ�����ͷ����ڷ���Ķ���
 * @param fn, ����ռ��С
 * @param chunks, ����ɹ����ص�chunks��ַ�б�
 * @param vtData, ��̭������
     * @return int
     */
    int allocateChunk(size_t fn, std::vector<size_t> &chunks,
                      std::vector<HashMap::BlockData> &vtData);

    /**
 * @brief ��ȡ���ݳ���
     *
     * @return size_t
     */
    size_t getDataLen();

  public:
    /**
     * Map
     */
    HashMap *_pMap;

    /**
 * block�����׵�ַ, ��Ե�ַ
     */
    size_t _iHead;
  };

  ////////////////////////////////////////////////////////////////////////
  /*
 * �ڴ����ݿ������
   *
   */
  class BlockAllocator {
  public:
    /**
 * @brief ���캯��
     */
    BlockAllocator(HashMap *pMap)
        : _pMap(pMap), _pChunkAllocator(new MemMultiChunkAllocator()) {}

    /**
 * @brief ��������
     */
    ~BlockAllocator() {
      if (_pChunkAllocator != NULL) {
        delete _pChunkAllocator;
      }
      _pChunkAllocator = NULL;
    }

    /**
 * @brief ��ʼ��
 * @param pHeadAddr, ��ַ, ����Ӧ�ó���ľ��Ե�ַ
 * @param iSize, �ڴ��С
 * @param iMinBlockSize, ��С���ݿ��С
 * @param iMaxBlockSize, ������ݿ��С
 * @param fFactor, ����
     */
    void create(void *pHeadAddr, size_t iSize, size_t iMinBlockSize,
                size_t iMaxBlockSize, float fFactor) {
      _pChunkAllocator->create(pHeadAddr, iSize, iMinBlockSize, iMaxBlockSize,
                               fFactor);
    }

    /**
 * @brief ������
 * @param pAddr, ��ַ, ����Ӧ�ó���ľ��Ե�ַ
     */
    void connect(void *pHeadAddr) { _pChunkAllocator->connect(pHeadAddr); }

    /**
 * @brief ��չ�ռ�
     * @param pAddr
     * @param iSize
     */
    void append(void *pAddr, size_t iSize) {
      _pChunkAllocator->append(pAddr, iSize);
    }

    /**
 * @brief �ؽ�
     */
    void rebuild() { _pChunkAllocator->rebuild(); }

    /**
 * @brief ��ȡÿ�����ݿ�ͷ����Ϣ
     *
     * @return MemChunk::tagChunkHead
     */
    std::vector<MemChunk::tagChunkHead> getBlockDetail() const {
      return _pChunkAllocator->getBlockDetail();
    }

    /**
 * @brief ��ȡ�ڴ��С
     *
     * @return size_t
     */
    size_t getMemSize() const { return _pChunkAllocator->getMemSize(); }

    /**
 * @brief ��ȡ��������������
     *
     * @return size_t
     */
    size_t getCapacity() const { return _pChunkAllocator->getCapacity(); }

    /**
 * @brief ÿ��block�е�chunk����(ÿ��block�е�chunk������ͬ)
     *
     * @return vector<size_t>
     */
    std::vector<size_t> singleBlockChunkCount() const {
      return _pChunkAllocator->singleBlockChunkCount();
    }

    /**
 * @brief ��ȡ����block��chunk����
     *
     * @return size_t
     */
    size_t allBlockChunkCount() const {
      return _pChunkAllocator->allBlockChunkCount();
    }

    /**
 * @brief ���ڴ��з���һ���µ�Block
     *
 * @param index, block hash����
 * @param iAllocSize: in/��Ҫ����Ĵ�С, out/����Ŀ��С
 * @param vtData, �����ͷŵ��ڴ������
 * @return size_t, ��Ե�ַ,0��ʾû�пռ���Է���
     */
    size_t allocateMemBlock(size_t index, size_t &iAllocSize,
                            std::vector<HashMap::BlockData> &vtData);

    /**
 * @brief Ϊ��ַΪiAddr��Block����һ��chunk
     *
 * @param iAddr,�����Block�ĵ�ַ
 * @param iAllocSize, in/��Ҫ����Ĵ�С, out/����Ŀ��С
 * @param vtData �����ͷŵ��ڴ������
 * @return size_t, ��Ե�ַ,0��ʾû�пռ���Է���
     */
    size_t allocateChunk(size_t iAddr, size_t &iAllocSize,
                         std::vector<HashMap::BlockData> &vtData);

    /**
 * @brief �ͷ�Block
     * @param v
     */
    void deallocateMemBlock(const std::vector<size_t> &v);

    /**
 * @brief �ͷ�Block
     * @param v
     */
    void deallocateMemBlock(size_t v);

  protected:
    // copy
    BlockAllocator(const BlockAllocator &);
    // delete
    BlockAllocator &operator=(const BlockAllocator &);
    bool operator==(const BlockAllocator &mba) const;
    bool operator!=(const BlockAllocator &mba) const;

  public:
    /**
     * map
     */
    HashMap *_pMap;

    /**
 * chunk������
     */
    MemMultiChunkAllocator *_pChunkAllocator;
  };

  ////////////////////////////////////////////////////////////////
  /**
 * @brief map��������
   */
  class HashMapLockItem {
  public:
    /**
     *
     * @param pMap
     * @param iAddr
     */
    HashMapLockItem(HashMap *pMap, size_t iAddr);

    /**
     *
     * @param mcmdi
     */
    HashMapLockItem(const HashMapLockItem &mcmdi);

    /**
     *
     * @param mcmdi
     *
     * @return HashMapLockItem&
     */
    HashMapLockItem &operator=(const HashMapLockItem &mcmdi);

    /**
     *
     * @param mcmdi
     *
     * @return bool
     */
    bool operator==(const HashMapLockItem &mcmdi);

    /**
     *
     * @param mcmdi
     *
     * @return bool
     */
    bool operator!=(const HashMapLockItem &mcmdi);

    /**
 * @brief �Ƿ���������
     *
     * @return bool
     */
    bool isDirty();

    /**
 * @brief �Ƿ�ֻ��Key
     *
     * @return bool
     */
    bool isOnlyKey();

    /**
 * @brief ��ȡ���Syncʱ��
     *
     * @return time_t
     */
    time_t getSyncTime();

    /**
 * ��ȡֵ, ���ֻ��Key(isOnlyKey)�������, vΪ��
     * @return int
 * RT_OK:���ݻ�ȡOK
 * RT_ONLY_KEY: key��Ч, v��ЧΪ��
 * ����ֵ, �쳣
     *
     */
    int get(std::string &k, std::string &v);

    /**
 * @brief ��ȡֵ
     * @return int
 * RT_OK:���ݻ�ȡOK
 * ����ֵ, �쳣
     */
    int get(std::string &k);

    /**
 * @brief ��ȡ���ݿ���Ե�ַ
     *
     * @return size_t
     */
    size_t getAddr() const { return _iAddr; }

  protected:
    /**
 * @brief ��������
     * @param k
     * @param v
 * @param vtData, ��̭������
     * @return int
     */
    int set(const std::string &k, const std::string &v,
            std::vector<HashMap::BlockData> &vtData);

    /**
 * @brief ����Key, ������
     * @param k
     * @param vtData
     *
     * @return int
     */
    int set(const std::string &k, std::vector<HashMap::BlockData> &vtData);

    /**
     *
     * @param pKey
     * @param iKeyLen
     *
     * @return bool
     */
    bool equal(const std::string &k, std::string &v, int &ret);

    /**
     *
     * @param pKey
     * @param iKeyLen
     *
     * @return bool
     */
    bool equal(const std::string &k, int &ret);

    /**
 * @brief ��һ��item
     *
     * @return HashMapLockItem
     */
    void nextItem(int iType);

    /**
 * ��һ��item
     * @param iType
     */
    void prevItem(int iType);

    friend class HashMap;
    friend struct HashMap::HashMapLockIterator;

  private:
    /**
     * map
     */
    HashMap *_pMap;

    /**
 * block�ĵ�ַ
     */
    size_t _iAddr;
  };

  /////////////////////////////////////////////////////////////////////////
  /**
 * @brief ���������
   */
  struct HashMapLockIterator {
  public:
    /**
 *@brief ���������ʽ
     */
    enum {
 IT_BLOCK = 0, /**/
 IT_SET = 1, /*Set*/
 IT_GET = 2, /*Get*/
    };

    /**
 * ��������˳��
     */
    enum {
 IT_NEXT = 0, /**/
 IT_PREV = 1, /**/
    };

    /**
     *
     */
    HashMapLockIterator();

    /**
 * @brief ���캯��
 * @param iAddr, ��ַ
     * @param type
     */
    HashMapLockIterator(HashMap *pMap, size_t iAddr, int iType, int iOrder);

    /**
     * @brief copy
     * @param it
     */
    HashMapLockIterator(const HashMapLockIterator &it);

    /**
 * @brief ����
     * @param it
     *
     * @return HashMapLockIterator&
     */
    HashMapLockIterator &operator=(const HashMapLockIterator &it);

    /**
     *
     * @param mcmi
     *
     * @return bool
     */
    bool operator==(const HashMapLockIterator &mcmi);

    /**
     *
     * @param mv
     *
     * @return bool
     */
    bool operator!=(const HashMapLockIterator &mcmi);

    /**
 * @brief ǰ��++
     *
     * @return HashMapLockIterator&
     */
    HashMapLockIterator &operator++();

    /**
 * @brief ����++
     *
     * @return HashMapLockIterator&
     */
    HashMapLockIterator operator++(int);

    /**
     *
     *
     * @return HashMapLockItem&i
     */
    HashMapLockItem &operator*() { return _iItem; }

    /**
     *
     *
     * @return HashMapLockItem*
     */
    HashMapLockItem *operator->() { return &_iItem; }

  public:
    /**
     *
     */
    HashMap *_pMap;

    /**
     *
     */
    HashMapLockItem _iItem;

    /**
 * �������ķ�ʽ
     */
    int _iType;

    /**
 * ��������˳��
     */
    int _iOrder;
  };

  ////////////////////////////////////////////////////////////////
  /**
 * @brief map��HashItem��, һ��HashItem��Ӧ���������
   */
  class HashMapItem {
  public:
    /**
     *
     * @param pMap
     * @param iIndex
     */
    HashMapItem(HashMap *pMap, size_t iIndex);

    /**
     *
     * @param mcmdi
     */
    HashMapItem(const HashMapItem &mcmdi);

    /**
     *
     * @param mcmdi
     *
     * @return HashMapItem&
     */
    HashMapItem &operator=(const HashMapItem &mcmdi);

    /**
     *
     * @param mcmdi
     *
     * @return bool
     */
    bool operator==(const HashMapItem &mcmdi);

    /**
     *
     * @param mcmdi
     *
     * @return bool
     */
    bool operator!=(const HashMapItem &mcmdi);

    /**
 * @brief ��ȡ��ǰhashͰ����������, ע��ֻ��ȡ��key/value������
 * ����ֻ��key������, ����ȡ
     *
     * @return
     */
    void get(std::vector<HashMap::BlockData> &vtData);

    /**
     *
     *
     * @return int
     */
    int getIndex() const { return _iIndex; }

    /**
 * @brief ��һ��item
     *
     */
    void nextItem();

    /**
 * ���õ�ǰhashͰ����������Ϊ�����ݣ�ע��ֻ������key/value������
 * ����ֻ��key������, ������
     * @param
     * @return int
     */
    int setDirty();

    friend class HashMap;
    friend struct HashMap::HashMapIterator;

  private:
    /**
     * map
     */
    HashMap *_pMap;

    /**
 * ���ݿ��ַ
     */
    size_t _iIndex;
  };

  /////////////////////////////////////////////////////////////////////////
  /**
 * @brief ���������
   */
  struct HashMapIterator {
  public:
    /**
 * @brief ���캯��
     */
    HashMapIterator();

    /**
 * @brief ���캯��
 * @param iIndex, ��ַ
     * @param type
     */
    HashMapIterator(HashMap *pMap, size_t iIndex);

    /**
     * @brief copy
     * @param it
     */
    HashMapIterator(const HashMapIterator &it);

    /**
 * @brief ����
     * @param it
     *
     * @return HashMapLockIterator&
     */
    HashMapIterator &operator=(const HashMapIterator &it);

    /**
     *
     * @param mcmi
     *
     * @return bool
     */
    bool operator==(const HashMapIterator &mcmi);

    /**
     *
     * @param mv
     *
     * @return bool
     */
    bool operator!=(const HashMapIterator &mcmi);

    /**
 * @brief ǰ��++
     *
     * @return HashMapIterator&
     */
    HashMapIterator &operator++();

    /**
 * @brief ����++
     *
     * @return HashMapIterator&
     */
    HashMapIterator operator++(int);

    /**
     *
     *
     * @return HashMapItem&i
     */
    HashMapItem &operator*() { return _iItem; }

    /**
     *
     *
     * @return HashMapItem*
     */
    HashMapItem *operator->() { return &_iItem; }

  public:
    /**
     *
     */
    HashMap *_pMap;

    /**
     *
     */
    HashMapItem _iItem;
  };

  //////////////////////////////////////////////////////////////////////////////////////////////////

  /**
 * @brief mapͷ
   */
  struct tagMapHead {
 char _cMaxVersion; /**/
 char _cMinVersion; /**/
 bool _bReadOnly; /**/
 bool _bAutoErase; /**/
 char _cEraseMode; /*:0x00:Get, 0x01:Set*/
 size_t _iMemSize; /**/
 size_t _iMinDataSize; /**/
 size_t _iMaxDataSize; /**/
 float _fFactor; /**/
 float _fRadio; /*chunks/hash*/
 size_t _iElementCount; /**/
 size_t _iEraseCount; /**/
 size_t _iDirtyCount; /**/
 size_t _iSetHead; /*Set*/
 size_t _iSetTail; /*Set*/
 size_t _iGetHead; /*Get*/
 size_t _iGetTail; /*Get*/
 size_t _iDirtyTail; /**/
 time_t _iSyncTime; /**/
 size_t _iUsedChunk; /**/
 size_t _iGetCount; /*get*/
 size_t _iHitCount; /**/
 size_t _iBackupTail; /**/
 size_t _iSyncTail; /**/
 size_t _iOnlyKeyCount; /* OnlyKey*/
 size_t _iReserve[4]; /**/
  } __attribute__((packed));

  /**
 * @brief ��Ҫ�޸ĵĵ�ַ
   */
  struct tagModifyData {
 size_t _iModifyAddr; /**/
 char _cBytes; /**/
 size_t _iModifyValue; /**/
  } __attribute__((packed));

  /**
 * �޸����ݿ�ͷ��
   */
  struct tagModifyHead {
 char _cModifyStatus; /*: 0:, 1: , 2:,
                            û��copy���ڴ���*/
 size_t _iNowIndex; /*, 10*/
 tagModifyData _stModifyData[20]; /*20*/
  } __attribute__((packed));

  /**
   * HashItem
   */
  struct tagHashItem {
 size_t _iBlockAddr; /**/
 uint32_t _iListCount; /**/
  } __attribute__((packed)); // 64, 3264
#if __WORDSIZE == 64

 //
  enum {
 MAX_VERSION = 0, /*map*/
 MIN_VERSION = 3, /*map*/
  };

#else
 //
  enum {
 MAX_VERSION = 0, /*map*/
 MIN_VERSION = 2, /*map*/
  };

#endif

  /**
 *@brief ������̭��ʽ
   */
  enum {
 ERASEBYGET = 0x00, /*Get*/
 ERASEBYSET = 0x01, /*Set*/
  };

  /**
 * @brief get, set��int����ֵ
   */
  enum {
 RT_OK = 0, /**/
 RT_DIRTY_DATA = 1, /**/
 RT_NO_DATA = 2, /**/
 RT_NEED_SYNC = 3, /**/
 RT_NONEED_SYNC = 4, /**/
 RT_ERASE_OK = 5, /**/
 RT_READONLY = 6, /*map*/
 RT_NO_MEMORY = 7, /**/
 RT_ONLY_KEY = 8, /*Key, Value*/
 RT_NEED_BACKUP = 9, /**/
 RT_NO_GET = 10, /*GET*/
 RT_DECODE_ERR = -1, /**/
 RT_EXCEPTION_ERR = -2, /**/
 RT_LOAD_DATA_ERR = -3, /**/
 RT_VERSION_MISMATCH_ERR = -4, /**/
 RT_DUMP_FILE_ERR = -5, /*dump*/
 RT_LOAL_FILE_ERR = -6, /*load*/
 RT_NOTALL_ERR = -7, /**/
  };

  /**
 * @brief ���������
   */
  typedef HashMapIterator hash_iterator;
  typedef HashMapLockIterator lock_iterator;

  /**
 * @brief ����hash������
   */
  typedef Functor<size_t, TL::TLMaker<const std::string &>::Result> hash_functor;

  //////////////////////////////////////////////////////////////////////////////////////////////

  /**
 * @brief ���캯��
   */
  HashMap()
      : _iMinDataSize(0), _iMaxDataSize(0), _fFactor(1.0), _fRadio(2),
        _pDataAllocator(new BlockAllocator(this)), _lock_end(this, 0, 0, 0),
        _end(this, (size_t)(-1)), _hashf(std::hash<std::string>()) {}

  /**
 * @brief ����hash��������ʼ�����ݿ�ƽ����С
 * ��ʾ�ڴ�����ʱ�򣬻����n����С�飬 n������С��*�������ӣ�,
 * n������С��*��������*�������ӣ�..., ֱ��n������ n��hashmap�Լ����������
 * ���ַ������ͨ�������ݿ��¼�䳤�Ƚ϶��ʹ�ã� ���ڽ�Լ�ڴ棬������ݼ�¼�������Ǳ䳤�ģ�
 * ����С��=���죬��������=1�Ϳ�����
 * @param iMinDataSize ��С���ݿ��С
 * @param iMaxDataSize ������ݿ��С
 * @param fFactor ��������
   */
  void initDataBlockSize(size_t iMinDataSize, size_t iMaxDataSize,
                         float fFactor);

  /**
 * @brief ʼ��chunk���ݿ�/hash���ֵ,
 * 	 Ĭ����2,����Ҫ���ı�����create֮ǰ����
   *
   * @param fRadio
   */
  void initHashRadio(float fRadio) { _fRadio = fRadio; }

  /**
 * @brief ��ʼ��, ֮ǰ��Ҫ����:initDataAvgSize��initHashRadio
 * @param pAddr ���Ե�ַ
 * @param iSize ��С
 * @return ʧ�����׳��쳣
   */
  void create(void *pAddr, size_t iSize);

  /**
 * @brief ���ӵ��ڴ��
 * @param pAddr, ��ַ
 * @param iSize, �ڴ��С
 * @return ʧ�����׳��쳣
   */
  void connect(void *pAddr, size_t iSize);

  /**
   *  @brief
 * ԭ�������ݿ��������չ�ڴ�,ע��ͨ��ֻ�ܶ�mmap�ļ���Ч
 * (���iSize�ȱ������ڴ��С,�򷵻�-1)
 * @param pAddr, ��չ��Ŀռ�
   * @param iSize
 * @return 0:�ɹ�, -1:ʧ��
   */
  int append(void *pAddr, size_t iSize);

  /**
 * @brief ��ȡÿ�ִ�С�ڴ���ͷ����Ϣ
   *
 * @return vector<MemChunk::tagChunkHead>: ��ͬ��С�ڴ��ͷ����Ϣ
   */
  std::vector<MemChunk::tagChunkHead> getBlockDetail() {
    return _pDataAllocator->getBlockDetail();
  }

  /**
 * @brief ����block��chunk�ĸ���
   *
   * @return size_t
   */
  size_t allBlockChunkCount() { return _pDataAllocator->allBlockChunkCount(); }

  /**
 * @brief ÿ��block��chunk�ĸ���(��ͬ��С�ڴ��ĸ�����ͬ)
   *
   * @return vector<size_t>
   */
  std::vector<size_t> singleBlockChunkCount() {
    return _pDataAllocator->singleBlockChunkCount();
  }

  /**
 * @brief ��ȡhashͰ�ĸ���
   *
   * @return size_t
   */
  size_t getHashCount() { return _hash.size(); }

  /**
 * @brief ��ȡԪ�صĸ���
   *
   * @return size_t
   */
  size_t size() { return _pHead->_iElementCount; }

  /**
 * @brief ������Ԫ�ظ���
   *
   * @return size_t
   */
  size_t dirtyCount() { return _pHead->_iDirtyCount; }

  /**
 * @brief OnlyKey����Ԫ�ظ���
   *
   * @return size_t
   */
  size_t onlyKeyCount() { return _pHead->_iOnlyKeyCount; }

  /**
 * @brief ����ÿ����̭����
   * @param n
   */
  void setEraseCount(size_t n) { _pHead->_iEraseCount = n; }

  /**
 * @brief ��ȡÿ����̭����
   *
   * @return size_t
   */
  size_t getEraseCount() { return _pHead->_iEraseCount; }

  /**
 * @brief ����ֻ��
   * @param bReadOnly
   */
  void setReadOnly(bool bReadOnly) { _pHead->_bReadOnly = bReadOnly; }

  /**
 * @brief �Ƿ�ֻ��
   *
   * @return bool
   */
  bool isReadOnly() { return _pHead->_bReadOnly; }

  /**
 * @brief �����Ƿ�����Զ���̭
   * @param bAutoErase
   */
  void setAutoErase(bool bAutoErase) { _pHead->_bAutoErase = bAutoErase; }

  /**
 * @brief �Ƿ�����Զ���̭
   *
   * @return bool
   */
  bool isAutoErase() { return _pHead->_bAutoErase; }

  /**
 * @brief ������̭��ʽ
   * HashMap::ERASEBYGET
   * HashMap::ERASEBYSET
   * @param cEraseMode
   */
  void setEraseMode(char cEraseMode) { _pHead->_cEraseMode = cEraseMode; }

  /**
 * @brief ��ȡ��̭��ʽ
   *
   * @return bool
   */
  char getEraseMode() { return _pHead->_cEraseMode; }

  /**
 * @brief ���û�дʱ��(��)
   * @param iSyncTime
   */
  void setSyncTime(time_t iSyncTime) { _pHead->_iSyncTime = iSyncTime; }

  /**
 * @brief ��ȡ��дʱ��
   *
   * @return time_t
   */
  time_t getSyncTime() { return _pHead->_iSyncTime; }

  /**
 * @brief ��ȡͷ��������Ϣ
   *
   * @return tagMapHead&
   */
  tagMapHead &getMapHead() { return *_pHead; }

  /**
 * @brief ����hash��ʽ
   * @param hash_of
   */
  void setHashFunctor(hash_functor hashf) { _hashf = hashf; }

  /**
 * @brief ����hash������
   *
   * @return hash_functor&
   */
  hash_functor &getHashFunctor() { return _hashf; }

  /**
   * @brief  hash item
   * @param index
   *
   * @return tagHashItem&
   */
  tagHashItem *item(size_t iIndex) { return &_hash[iIndex]; }

  /**
 * @brief dump���ļ�
   * @param sFile
   *
   * @return int
 * RT_DUMP_FILE_ERR: dump���ļ�����
 * RT_OK: dump���ļ��ɹ�
   */
  int dump2file(const std::string &sFile);

  /**
 * @brief ���ļ�load
   * @param sFile
   *
   * @return int
 * RT_LOAL_FILE_ERR: load����
 * RT_VERSION_MISMATCH_ERR: �汾��һ��
 * RT_OK: load�ɹ�
   */
  int load5file(const std::string &sFile);

  /**
   *  @brief
 * �޸�hash����Ϊi��hash��(i���ܲ���hashmap������ֵ)
   * @param i
   * @param bRepair
   *
   * @return int
   */
  int recover(size_t i, bool bRepair);

  /**
 * @brief ���hashmap
 * ����map�����ݻָ�����ʼ״̬
   */
  void clear();

  /**
 * @brief ������ݸɾ�״̬
   * @param k
   *
   * @return int
 * RT_NO_DATA: û�е�ǰ����
 * RT_ONLY_KEY:ֻ��Key
 * RT_DIRTY_DATA: ��������
 * RT_OK: �Ǹɾ�����
 * ��������ֵ: ����
   */
  int checkDirty(const std::string &k);

  /**
 * @brief ����Ϊ������, �޸�SETʱ����,
 * �ᵼ�����ݻ�д
   * @param k
   *
   * @return int
 * RT_READONLY: ֻ��
 * RT_NO_DATA: û�е�ǰ����
 * RT_ONLY_KEY:ֻ��Key
 * RT_OK: ���������ݳɹ�
 * ��������ֵ: ����
   */
  int setDirty(const std::string &k);

  /**
 * ���ݻ�дʧ�ܺ���������Ϊ������
   * @param k
   *
   * @return int
 * RT_READONLY: ֻ��
 * RT_NO_DATA: û�е�ǰ����
 * RT_ONLY_KEY:ֻ��Key
 * RT_OK: ���������ݳɹ�
 * ��������ֵ: ����
   */
  int setDirtyAfterSync(const std::string &k);

  /**
 * @brief ����Ϊ�ɾ�����, �޸�SET��,
 * �������ݲ���д
   * @param k
   *
   * @return int
 * RT_READONLY: ֻ��
 * RT_NO_DATA: û�е�ǰ����
 * RT_ONLY_KEY:ֻ��Key
 * RT_OK: ���óɹ�
 * ��������ֵ: ����
   */
  int setClean(const std::string &k);

  /**
 * @brief ��ȡ����, �޸�GETʱ����
   * @param k
   * @param v
 * @param iSyncTime:�����ϴλ�д��ʱ��
   *
   * @return int:
 * RT_NO_DATA: û������
 * RT_ONLY_KEY:ֻ��Key
 * RT_OK:��ȡ���ݳɹ�
 * ��������ֵ: ����
   */
  int get(const std::string &k, std::string &v, time_t &iSyncTime);

  /**
 * @brief ��ȡ����, �޸�GETʱ����
   * @param k
   * @param v
   *
   * @return int:
 * RT_NO_DATA: û������
 * RT_ONLY_KEY:ֻ��Key
 * RT_OK:��ȡ���ݳɹ�
 * ��������ֵ: ����
   */
  int get(const std::string &k, std::string &v);

  /**
 * @brief ��������, �޸�ʱ����,
 * �ڴ治��ʱ���Զ���̭�ϵ�����
 * @param k: �ؼ���
 * @param v: ֵ
 * @param bDirty: �Ƿ���������
 * @param vtData: ����̭�ļ�¼
   * @return int:
 * RT_READONLY: mapֻ��
 * RT_NO_MEMORY: û�пռ�(����̭��������»����)
 * RT_OK: ���óɹ�
 * ��������ֵ: ����
   */
  int set(const std::string &k, const std::string &v, bool bDirty,
          std::vector<BlockData> &vtData);

  /**
 * @brief ����key, ��������
   * @param k
   * @param vtData
   *
   * @return int
 * RT_READONLY: mapֻ��
 * RT_NO_MEMORY: û�пռ�(����̭��������»����)
 * RT_OK: ���óɹ�
 * ��������ֵ: ����
   */
  int set(const std::string &k, std::vector<BlockData> &vtData);

  /**
 * @brief ɾ������
 * @param k, �ؼ���
 * @param data, ��ɾ���ļ�¼
   * @return int:
 * RT_READONLY: mapֻ��
 * RT_NO_DATA: û�е�ǰ����
 * RT_ONLY_KEY:ֻ��Key, ɾ���ɹ�
 * RT_OK: ɾ�����ݳɹ�
 * ��������ֵ: ����
   */
  int del(const std::string &k, BlockData &data);

  /**
 * @brief ��̭����, ÿ��ɾ��һ��, ����Getʱ����̭
 * �ⲿѭ�����øýӿ���̭����
 * ֱ��: Ԫ�ظ���/chunks * 100 < radio, bCheckDirty
 * Ϊtrueʱ����������������̭����
 * @param radio: �����ڴ�chunksʹ�ñ��� 0< radio < 100
 * @param data: ��ǰ��ɾ����һ����¼
   * @return int:
 * RT_READONLY: mapֻ��
 * RT_OK: �����ټ�����̭��
 * RT_ONLY_KEY:ֻ��Key, ɾ���ɹ�
 * RT_DIRTY_DATA:�����������ݣ���bCheckDirty=trueʱ���п��ܲ������ַ���ֵ
 * RT_ERASE_OK:��̭��ǰ���ݳɹ�, ������̭
 * ��������ֵ: ����, ͨ������, ��������erase��̭
   */
  int erase(int radio, BlockData &data, bool bCheckDirty = false);

  /**
 * @brief ��д, ÿ�η�����Ҫ��д��һ��
 * ���ݻ�дʱ���뵱ǰʱ�䳬��_pHead->_iSyncTime����Ҫ��д
 * _pHead->_iSyncTime��setSyncTime�����趨, Ĭ��10����

 * �ⲿѭ�����øú������л�д
 * mapֻ��ʱ��Ȼ���Ի�д
 * @param iNowTime: ��ǰʱ��
 * ��дʱ���뵱ǰʱ�����_pHead->_iSyncTime����Ҫ��д
 * @param data : ��д������
   * @return int:
 * RT_OK: ������������ͷ����, ����sleepһ���ٳ���
 * RT_ONLY_KEY:ֻ��Key, ɾ���ɹ�, ��ǰ���ݲ�Ҫ��д,��������sync��д
 * RT_NEED_SYNC:��ǰ���ص�data������Ҫ��д
 * RT_NONEED_SYNC:��ǰ���ص�data���ݲ���Ҫ��д
 * ��������ֵ: ����, ͨ������, ��������sync��д
   */
  int sync(time_t iNowTime, BlockData &data);

  /**
 * @brief ��ʼ��д, ������дָ��
   */
  void sync();

  /**
 * @brief ��ʼ����֮ǰ���øú���
   *
 * @param bForceFromBegin: �Ƿ�ǿ����ͷ��ʼ����
   * @return void
   */
  void backup(bool bForceFromBegin = false);

  /**
 * @brief ��ʼ��������, ÿ�η�����Ҫ���ݵ�һ������
   * @param data
   *
   * @return int
 * RT_OK: �������
 * RT_NEED_BACKUP:��ǰ���ص�data������Ҫ����
 * RT_ONLY_KEY:ֻ��Key, ��ǰ���ݲ�Ҫ����
 * ��������ֵ: ����, ͨ������, ��������backup
   */
  int backup(BlockData &data);

  /////////////////////////////////////////////////////////////////////////////////////////
 // map, map

  /**
 * @brief ����
   *
   * @return
   */
  lock_iterator end() { return _lock_end; }

  /**
 * @brief ����Key��������
   * @param string
   */
  lock_iterator find(const std::string &k);

  /**
 * @brief block����
   *
   * @return lock_iterator
   */
  lock_iterator begin();

  /**
 * @brief block����
   *
   * @return lock_iterator
   */
  lock_iterator rbegin();

  /**
 * @brief ��Setʱ������ĵ�����
   *
   * @return lock_iterator
   */
  lock_iterator beginSetTime();

  /**
 * @brief Set������ĵ�����
   *
   * @return lock_iterator
   */
  lock_iterator rbeginSetTime();

  /**
 * @brief ��Getʱ������ĵ�����
   *
   * @return lock_iterator
   */
  lock_iterator beginGetTime();

  /**
 * @brief Get������ĵ�����
   *
   * @return lock_iterator
   */
  lock_iterator rbeginGetTime();

  /**
 * @brief ��ȡ������β��������(�ʱ��û�в�����������)
   *
 * ���صĵ�����++��ʾ����ʱ��˳��==>(���ʱ��û�в�����������)
   *
   * @return lock_iterator
   */
  lock_iterator beginDirty();

  /////////////////////////////////////////////////////////////////////////////////////////
 // map, map

  /**
 * @brief ����hashͰ����
   *
   * @return hash_iterator
   */
  hash_iterator hashBegin();

  /**
 * @brief ����
   *
   * @return
   */
  hash_iterator hashEnd() { return _end; }

  /**
 * ��ȡָ���±��hash_iterator
   * @param iIndex
   *
   * @return hash_iterator
   */
  hash_iterator hashIndex(size_t iIndex);

  /**
 * @brief ����
   *
   * @return string
   */
  std::string desc();

  /**
 * @brief �޸ĸ��µ��ڴ���
   */
  void doUpdate(bool bUpdate = false);

protected:
  friend class Block;
  friend class BlockAllocator;
  friend struct HashMapIterator;
  friend class HashMapItem;
  friend struct HashMapLockIterator;
  friend class HashMapLockItem;

 // copy
  HashMap(const HashMap &mcm);
 //
  HashMap &operator=(const HashMap &mcm);

  /**
 * @brief ��ʼ��
   * @param pAddr
   */
  void init(void *pAddr);

  /**
 * @brief ���������ݸ���
   */
  void incDirtyCount() {
    update(&_pHead->_iDirtyCount, _pHead->_iDirtyCount + 1);
  }

  /**
 * @brief ���������ݸ���
   */
  void delDirtyCount() {
    update(&_pHead->_iDirtyCount, _pHead->_iDirtyCount - 1);
  }

  /**
 * @brief �������ݸ���
   */
  void incElementCount() {
    update(&_pHead->_iElementCount, _pHead->_iElementCount + 1);
  }

  /**
 * @brief �������ݸ���
   */
  void delElementCount() {
    update(&_pHead->_iElementCount, _pHead->_iElementCount - 1);
  }

  /**
 * @brief ����OnlyKey���ݸ���
   */
  void incOnlyKeyCount() {
    update(&_pHead->_iOnlyKeyCount, _pHead->_iOnlyKeyCount + 1);
  }

  /**
 * ����OnlyKey���ݸ���
   */
  void delOnlyKeyCount() {
    update(&_pHead->_iOnlyKeyCount, _pHead->_iOnlyKeyCount - 1);
  }

  /**
 * @brief ����Chunk��
 * ֱ�Ӹ���, ��Ϊ�п���һ�η����chunk����
 * �������������ڴ�ռ�, ����Խ�����
   */
  void incChunkCount() { _pHead->_iUsedChunk++; }

  /**
 * @brief ����Chunk��
 * ֱ�Ӹ���, ��Ϊ�п���һ���ͷŵ�chunk����
 * �������������ڴ�ռ�, ����Խ�����
   */
  void delChunkCount() { _pHead->_iUsedChunk--; }

  /**
 * @brief ����hit����
   */
  void incGetCount() { update(&_pHead->_iGetCount, _pHead->_iGetCount + 1); }

  /**
 * @brief �������д���
   */
  void incHitCount() { update(&_pHead->_iHitCount, _pHead->_iHitCount + 1); }

  /**
 * @brief ĳhash�������ݸ���+1
   * @param index
   */
  void incListCount(uint32_t index) {
    update(&item(index)->_iListCount, item(index)->_iListCount + 1);
  }

  /**
 * @brief ĳhash�������ݸ���+1
   * @param index
   */
  void delListCount(size_t index) {
    update(&item(index)->_iListCount, item(index)->_iListCount - 1);
  }

  /**
 * @brief ��Ե�ַ���ɾ��Ե�ַ
   * @param iAddr
   *
   * @return void*
   */
  void *getAbsolute(size_t iAddr) { return (void *)((char *)_pHead + iAddr); }

  /**
 * @brief ���Ե�ַ������Ե�ַ
   *
   * @return size_t
   */
  size_t getRelative(void *pAddr) { return (char *)pAddr - (char *)_pHead; }

  /**
 * @brief ��̭iNowAddr֮�������(������̭������̭)
 * @param iNowAddr, ��ǰBlock�������ڷ���ռ�, ���ܱ���̭
 * 0��ʾ��ֱ�Ӹ�����̭������̭
 * @param vector<BlockData>, ����̭������
 * @return size_t,��̭�����ݸ���
   */
  size_t eraseExcept(size_t iNowAddr, std::vector<BlockData> &vtData);

  /**
 * @brief ����Key����hashֵ
   * @param pKey
   * @param iKeyLen
   *
   * @return size_t
   */
  size_t hashIndex(const std::string &k);

  /**
 * @brief ����Key��������
   *
   */
  lock_iterator find(const std::string &k, size_t index, std::string &v, int &ret);

  /**
 * @brief ����Key��������
   * @param mb
   */
  lock_iterator find(const std::string &k, size_t index, int &ret);

  /**
 * @brief ����hash������
   * @param iMaxHash
   * @param iMinHash
   * @param fAvgHash
   */
  void analyseHash(uint32_t &iMaxHash, uint32_t &iMinHash, float &fAvgHash);

  /**
 * @brief �޸ľ����ֵ
   * @param iModifyAddr
   * @param iModifyValue
   */
  void update(void *iModifyAddr, size_t iModifyValue);

#if __WORDSIZE == 64
  void update(void *iModifyAddr, uint32_t iModifyValue);
#endif

  /**
   *
   * @param iModifyAddr
   * @param iModifyValue
   */
  void update(void *iModifyAddr, bool bModifyValue);

  /**
 * @brief ��ȡ����n����n���������
   * @param n
   *
   * @return size_t
   */
  size_t getMinPrimeNumber(size_t n);

protected:
  /**
 * ����ָ��
   */
  tagMapHead *_pHead;

  /**
 * ��С�����ݿ��С
   */
  size_t _iMinDataSize;

  /**
 * �������ݿ��С
   */
  size_t _iMaxDataSize;

  /**
 * �仯����
   */
  float _fFactor;

  /**
 * ����chunk���ݿ�/hash���ֵ
   */
  float _fRadio;

  /**
 * hash����
   */
  MemVector<tagHashItem> _hash;

  /**
 * �޸����ݿ�
   */
  tagModifyHead *_pstModifyHead;

  /**
 * block����������
   */
  BlockAllocator *_pDataAllocator;

  /**
 * β��
   */
  lock_iterator _lock_end;

  /**
 * β��
   */
  hash_iterator _end;

  /**
 * hashֵ���㹫ʽ
   */
  hash_functor _hashf;
};


} // namespace tinylib

