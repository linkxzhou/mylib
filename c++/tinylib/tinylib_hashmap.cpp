#include "tinylib_common.h"
#include "tinylib_hashmap.h"

namespace tinylib {

int HashMap::Block::getBlockData(HashMap::BlockData &data) {
  data._dirty = isDirty();
  data._synct = getSyncTime();

  std::string s;
  int ret = get(s);

  if (ret != HashMap::RT_OK) {
    return ret;
  }

  try {
    PackOut po(s.c_str(), s.length());
    po >> data._key;

 // Key
    if (!isOnlyKey()) {
      po >> data._value;
    } else {
      return HashMap::RT_ONLY_KEY;
    }
  } catch (std::exception&ex) {
    ret = HashMap::RT_DECODE_ERR;
  }

  return ret;
}

size_t HashMap::Block::getLastBlockHead() {
  size_t iHead = _iHead;

  while (getBlockHead(iHead)->_iBlockNext != 0) {
    iHead = getBlockHead(iHead)->_iBlockNext;
  }
  return iHead;
}

int HashMap::Block::get(void *pData, size_t &iDataLen) {
 // chunk,
 // chunk
  if (!getBlockHead()->_bNextChunk) {
    memcpy(pData, getBlockHead()->_cData,
           std::min(getBlockHead()->_iDataLen, iDataLen));
    iDataLen = getBlockHead()->_iDataLen;
    return HashMap::RT_OK;
  } else {
    size_t iUseSize = getBlockHead()->_iSize - sizeof(tagBlockHead);
    size_t iCopyLen = std::min(iUseSize, iDataLen); // copyblock
    memcpy(pData, getBlockHead()->_cData, iCopyLen);
    if (iDataLen < iUseSize) {
 return HashMap::RT_NOTALL_ERR; // copy
    }

 // copy
    size_t iHasLen = iCopyLen;
 //
    size_t iLeftLen = iDataLen - iCopyLen;

    tagChunkHead *pChunk = getChunkHead(getBlockHead()->_iNextChunk);
    while (iHasLen < iDataLen) {
      iUseSize = pChunk->_iSize - sizeof(tagChunkHead);
      if (!pChunk->_bNextChunk) {
 // copychunk
        size_t iCopyLen = std::min(pChunk->_iDataLen, iLeftLen);
        memcpy((char *)pData + iHasLen, pChunk->_cData, iCopyLen);
        iDataLen = iHasLen + iCopyLen;

        if (iLeftLen < pChunk->_iDataLen) {
 return HashMap::RT_NOTALL_ERR; // copy
        }

        return HashMap::RT_OK;
      } else {
        size_t iCopyLen = std::min(iUseSize, iLeftLen); // copychunk
        memcpy((char *)pData + iHasLen, pChunk->_cData, iCopyLen);
        if (iLeftLen <= iUseSize) {
          iDataLen = iHasLen + iCopyLen;
 return HashMap::RT_NOTALL_ERR; // copy
        } // copychunk
        iHasLen += iCopyLen;
        iLeftLen -= iCopyLen;

        pChunk = getChunkHead(pChunk->_iNextChunk);
      }
    }
  }

  return HashMap::RT_OK;
}

int HashMap::Block::get(std::string &s) {
  size_t iLen = getDataLen();

  char *cData = new char[iLen];
  size_t iGetLen = iLen;
  int ret = get(cData, iGetLen);
  if (ret == HashMap::RT_OK) {
    s.assign(cData, iGetLen);
  }

  delete[] cData;

  return ret;
}

int HashMap::Block::set(const void *pData, size_t iDataLen, bool bOnlyKey,
                          std::vector<HashMap::BlockData> &vtData) {
 // chunk
  int ret = allocate(iDataLen, vtData);
  if (ret != HashMap::RT_OK) {
    return ret;
  }

  if (bOnlyKey) {
 //
    if (getBlockHead()->_bDirty) {
      _pMap->delDirtyCount();
    }

 // 
    getBlockHead()->_bDirty = false;

 // OnlyKey
    if (!getBlockHead()->_bOnlyKey) {
      _pMap->incOnlyKeyCount();
    }
  } else {
 //
    if (!getBlockHead()->_bDirty) {
      _pMap->incDirtyCount();
    }

 // 
    getBlockHead()->_bDirty = true;

 // OnlyKey
    if (getBlockHead()->_bOnlyKey) {
      _pMap->delOnlyKeyCount();
    }
  }

 // Key
  getBlockHead()->_bOnlyKey = bOnlyKey;

  size_t iUseSize = getBlockHead()->_iSize - sizeof(tagBlockHead);
 // chunk,
 // chunk
  if (!getBlockHead()->_bNextChunk) {
    memcpy(getBlockHead()->_cData, (char *)pData, iDataLen);
 // copy,
    getBlockHead()->_iDataLen = iDataLen;
  } else {
 // copyblock
    memcpy(getBlockHead()->_cData, (char *)pData, iUseSize);
 //
    size_t iLeftLen = iDataLen - iUseSize;
    size_t iCopyLen = iUseSize;

    tagChunkHead *pChunk = getChunkHead(getBlockHead()->_iNextChunk);
    while (true) {
 // chunk
      iUseSize = pChunk->_iSize - sizeof(tagChunkHead);

      if (!pChunk->_bNextChunk) {
        assert(iUseSize >= iLeftLen); // copychunk
        memcpy(pChunk->_cData, (char *)pData + iCopyLen, iLeftLen);
 // chunk, , copy
        pChunk->_iDataLen = iLeftLen;
        iCopyLen += iLeftLen;
        iLeftLen -= iLeftLen;
        break;
      } else {
 // copychunk
        memcpy(pChunk->_cData, (char *)pData + iCopyLen, iUseSize);
        iCopyLen += iUseSize;
        iLeftLen -= iUseSize;

        pChunk = getChunkHead(pChunk->_iNextChunk);
      }
    }
    assert(iLeftLen == 0);
  }

  _pMap->doUpdate(true);
  return HashMap::RT_OK;
}

void HashMap::Block::setDirty(bool b) {
  if (getBlockHead()->_bDirty != b) {
    if (b) {
      _pMap->incDirtyCount();
    } else {
      _pMap->delDirtyCount();
    }
    _pMap->update(&getBlockHead()->_bDirty, b);
    _pMap->doUpdate(true);
  }
}

bool HashMap::Block::nextBlock() {
  _iHead = getBlockHead()->_iBlockNext;

  return _iHead != 0;
}

bool HashMap::Block::prevBlock() {
  _iHead = getBlockHead()->_iBlockPrev;

  return _iHead != 0;
}

void HashMap::Block::deallocate() {
  std::vector<size_t> v;
  v.push_back(_iHead);

  if (getBlockHead()->_bNextChunk) {
    deallocate(getBlockHead()->_iNextChunk);
  }

  _pMap->_pDataAllocator->deallocateMemBlock(v);
}

void HashMap::Block::makeNew(size_t index, size_t iAllocSize) {
  getBlockHead()->_iSize = iAllocSize;
  getBlockHead()->_iIndex = index;
  getBlockHead()->_iSetNext = 0;
  getBlockHead()->_iSetPrev = 0;
  getBlockHead()->_iGetNext = 0;
  getBlockHead()->_iGetPrev = 0;
  getBlockHead()->_iSyncTime = 0;
  getBlockHead()->_iBlockNext = 0;
  getBlockHead()->_iBlockPrev = 0;
  getBlockHead()->_bNextChunk = false;
  getBlockHead()->_iDataLen = 0;
  getBlockHead()->_bDirty = true;
  getBlockHead()->_bOnlyKey = false;

  _pMap->incDirtyCount();
  _pMap->incElementCount();
  _pMap->incListCount(index);

 // block
  if (_pMap->item(index)->_iBlockAddr == 0) {
 // hash
    _pMap->update(&_pMap->item(index)->_iBlockAddr, _iHead);
    _pMap->update(&getBlockHead()->_iBlockNext, (size_t)0);
    _pMap->update(&getBlockHead()->_iBlockPrev, (size_t)0);
  } else {
 // hash,
    _pMap->update(&getBlockHead(_pMap->item(index)->_iBlockAddr)->_iBlockPrev,
                  _iHead);
    _pMap->update(&getBlockHead()->_iBlockNext,
                  _pMap->item(index)->_iBlockAddr);
    _pMap->update(&_pMap->item(index)->_iBlockAddr, _iHead);
    _pMap->update(&getBlockHead()->_iBlockPrev, (size_t)0);
  }

 // Set
  if (_pMap->_pHead->_iSetHead == 0) {
    assert(_pMap->_pHead->_iSetTail == 0);
    _pMap->update(&_pMap->_pHead->_iSetHead, _iHead);
    _pMap->update(&_pMap->_pHead->_iSetTail, _iHead);
  } else {
    assert(_pMap->_pHead->_iSetTail != 0);
    _pMap->update(&getBlockHead()->_iSetNext, _pMap->_pHead->_iSetHead);
    _pMap->update(&getBlockHead(_pMap->_pHead->_iSetHead)->_iSetPrev, _iHead);
    _pMap->update(&_pMap->_pHead->_iSetHead, _iHead);
  }

 // Get
  if (_pMap->_pHead->_iGetHead == 0) {
    assert(_pMap->_pHead->_iGetTail == 0);
    _pMap->update(&_pMap->_pHead->_iGetHead, _iHead);
    _pMap->update(&_pMap->_pHead->_iGetTail, _iHead);
  } else {
    assert(_pMap->_pHead->_iGetTail != 0);
    _pMap->update(&getBlockHead()->_iGetNext, _pMap->_pHead->_iGetHead);
    _pMap->update(&getBlockHead(_pMap->_pHead->_iGetHead)->_iGetPrev, _iHead);
    _pMap->update(&_pMap->_pHead->_iGetHead, _iHead);
  }

 //
  _pMap->doUpdate(true);
}

void HashMap::Block::erase() {
 ////////////////
  if (_pMap->_pHead->_iDirtyTail == _iHead) {
    _pMap->update(&_pMap->_pHead->_iDirtyTail, getBlockHead()->_iSetPrev);
  }

 ////////////////
  if (_pMap->_pHead->_iSyncTail == _iHead) {
    _pMap->update(&_pMap->_pHead->_iSyncTail, getBlockHead()->_iSetPrev);
  }

 ////////////////
  if (_pMap->_pHead->_iBackupTail == _iHead) {
    _pMap->update(&_pMap->_pHead->_iBackupTail, getBlockHead()->_iGetPrev);
  }

 //////////Set/////
  {
    bool bHead = (_pMap->_pHead->_iSetHead == _iHead);
    bool bTail = (_pMap->_pHead->_iSetTail == _iHead);

    if (!bHead) {
      if (bTail) {
        assert(getBlockHead()->_iSetNext == 0);
 // 
        _pMap->update(&_pMap->_pHead->_iSetTail, getBlockHead()->_iSetPrev);
        _pMap->update(&getBlockHead(getBlockHead()->_iSetPrev)->_iSetNext,
                      (size_t)0);
      } else {
 //
        assert(getBlockHead()->_iSetNext != 0);
        _pMap->update(&getBlockHead(getBlockHead()->_iSetPrev)->_iSetNext,
                      getBlockHead()->_iSetNext);
        _pMap->update(&getBlockHead(getBlockHead()->_iSetNext)->_iSetPrev,
                      getBlockHead()->_iSetPrev);
      }
    } else {
      if (bTail) {
        assert(getBlockHead()->_iSetNext == 0);
        assert(getBlockHead()->_iSetPrev == 0);
 // 0
        _pMap->update(&_pMap->_pHead->_iSetHead, (size_t)0);
        _pMap->update(&_pMap->_pHead->_iSetTail, (size_t)0);
      } else {
 // 
 //
        assert(getBlockHead()->_iSetNext != 0);
        _pMap->update(&_pMap->_pHead->_iSetHead, getBlockHead()->_iSetNext);
 // 0
        _pMap->update(&getBlockHead(getBlockHead()->_iSetNext)->_iSetPrev,
                      (size_t)0);
      }
    }
  }

 //////////Get/////
  //
  {
    bool bHead = (_pMap->_pHead->_iGetHead == _iHead);
    bool bTail = (_pMap->_pHead->_iGetTail == _iHead);

    if (!bHead) {
      if (bTail) {
        assert(getBlockHead()->_iGetNext == 0);
 // 
        _pMap->update(&_pMap->_pHead->_iGetTail, getBlockHead()->_iGetPrev);
        _pMap->update(&getBlockHead(getBlockHead()->_iGetPrev)->_iGetNext,
                      (size_t)0);
      } else {
 //
        assert(getBlockHead()->_iGetNext != 0);
        _pMap->update(&getBlockHead(getBlockHead()->_iGetPrev)->_iGetNext,
                      getBlockHead()->_iGetNext);
        _pMap->update(&getBlockHead(getBlockHead()->_iGetNext)->_iGetPrev,
                      getBlockHead()->_iGetPrev);
      }
    } else {
      if (bTail) {
        assert(getBlockHead()->_iGetNext == 0);
        assert(getBlockHead()->_iGetPrev == 0);
 // 0
        _pMap->update(&_pMap->_pHead->_iGetHead, (size_t)0);
        _pMap->update(&_pMap->_pHead->_iGetTail, (size_t)0);
      } else {
 // 
 //
        assert(getBlockHead()->_iGetNext != 0);
        _pMap->update(&_pMap->_pHead->_iGetHead, getBlockHead()->_iGetNext);
 // 0
        _pMap->update(&getBlockHead(getBlockHead()->_iGetNext)->_iGetPrev,
                      (size_t)0);
      }
    }
  }

 //////////block//////
  //
 // blockblock
  if (getBlockHead()->_iBlockPrev != 0) {
    _pMap->update(&getBlockHead(getBlockHead()->_iBlockPrev)->_iBlockNext,
                  getBlockHead()->_iBlockNext);
  }

 // block
  if (getBlockHead()->_iBlockNext != 0) {
    _pMap->update(&getBlockHead(getBlockHead()->_iBlockNext)->_iBlockPrev,
                  getBlockHead()->_iBlockPrev);
  }

 /////////hash,
 //hash///
  //
  _pMap->delListCount(getBlockHead()->_iIndex);
  if (getBlockHead()->_iBlockPrev == 0) {
 // hash,
    HashMap::tagHashItem *pItem = _pMap->item(getBlockHead()->_iIndex);
    assert(pItem->_iBlockAddr == _iHead);
    if (pItem->_iBlockAddr == _iHead) {
      _pMap->update(&pItem->_iBlockAddr, getBlockHead()->_iBlockNext);
    }
  }

 ///////////////////
  //
  if (isDirty()) {
    _pMap->delDirtyCount();
  }

  if (isOnlyKey()) {
    _pMap->delOnlyKeyCount();
  }

 //
  _pMap->delElementCount();

 //
  _pMap->doUpdate(true);

 //
  deallocate();
}

void HashMap::Block::refreshSetList() {
  assert(_pMap->_pHead->_iSetHead != 0);
  assert(_pMap->_pHead->_iSetTail != 0);

 //
  if (_pMap->_pHead->_iSyncTail == _iHead &&
      _pMap->_pHead->_iSetHead != _iHead) {
    _pMap->update(&_pMap->_pHead->_iSyncTail, getBlockHead()->_iSetPrev);
  }

 // 
 //
  if (_pMap->_pHead->_iDirtyTail == _iHead &&
      _pMap->_pHead->_iSetHead != _iHead) {
 //
    _pMap->update(&_pMap->_pHead->_iDirtyTail, getBlockHead()->_iSetPrev);
  } else if (_pMap->_pHead->_iDirtyTail == 0) {
 //
    _pMap->update(&_pMap->_pHead->_iDirtyTail, _iHead);
  }

 // set
  if (_pMap->_pHead->_iSetHead == _iHead) {
    _pMap->doUpdate(true);
 // Get
    refreshGetList();
    return;
  }

  size_t iPrev = getBlockHead()->_iSetPrev;
  size_t iNext = getBlockHead()->_iSetNext;

  assert(iPrev != 0);

 //
  _pMap->update(&getBlockHead()->_iSetNext, _pMap->_pHead->_iSetHead);
  _pMap->update(&getBlockHead(_pMap->_pHead->_iSetHead)->_iSetPrev, _iHead);
  _pMap->update(&_pMap->_pHead->_iSetHead, _iHead);
  _pMap->update(&getBlockHead()->_iSetPrev, (size_t)0);

 // Next
  _pMap->update(&getBlockHead(iPrev)->_iSetNext, iNext);

 // Prev
  if (iNext != 0) {
    _pMap->update(&getBlockHead(iNext)->_iSetPrev, iPrev);
  } else {
 //
    assert(_pMap->_pHead->_iSetTail == _iHead);
    _pMap->update(&_pMap->_pHead->_iSetTail, iPrev);
  }

  _pMap->doUpdate(true);

 // Get
  refreshGetList();
}

void HashMap::Block::refreshGetList() {
  assert(_pMap->_pHead->_iGetHead != 0);
  assert(_pMap->_pHead->_iGetTail != 0);

 //
  if (_pMap->_pHead->_iGetHead == _iHead) {
    return;
  }

  size_t iPrev = getBlockHead()->_iGetPrev;
  size_t iNext = getBlockHead()->_iGetNext;

  assert(iPrev != 0);

 //
  if (_pMap->_pHead->_iBackupTail == _iHead) {
    _pMap->update(&_pMap->_pHead->_iBackupTail, iPrev);
  }

 //
  _pMap->update(&getBlockHead()->_iGetNext, _pMap->_pHead->_iGetHead);
  _pMap->update(&getBlockHead(_pMap->_pHead->_iGetHead)->_iGetPrev, _iHead);
  _pMap->update(&_pMap->_pHead->_iGetHead, _iHead);
  _pMap->update(&getBlockHead()->_iGetPrev, (size_t)0);

 // Next
  _pMap->update(&getBlockHead(iPrev)->_iGetNext, iNext);

 // Prev
  if (iNext != 0) {
    _pMap->update(&getBlockHead(iNext)->_iGetPrev, iPrev);
  } else {
 //
    assert(_pMap->_pHead->_iGetTail == _iHead);
    _pMap->update(&_pMap->_pHead->_iGetTail, iPrev);
  }

  _pMap->doUpdate(true);
}

void HashMap::Block::deallocate(size_t iChunk) {
  tagChunkHead *pChunk = getChunkHead(iChunk);
  std::vector<size_t> v;
  v.push_back(iChunk);

 // chunk
  while (true) {
    if (pChunk->_bNextChunk) {
      v.push_back(pChunk->_iNextChunk);
      pChunk = getChunkHead(pChunk->_iNextChunk);
    } else {
      break;
    }
  }

 //
  _pMap->_pDataAllocator->deallocateMemBlock(v);
}

int HashMap::Block::allocate(size_t iDataLen,
                               std::vector<HashMap::BlockData> &vtData) {
  size_t fn = 0;

 //
  fn = getBlockHead()->_iSize - sizeof(tagBlockHead);
  if (fn >= iDataLen) {
 // block,
 // chunk
    if (getBlockHead()->_bNextChunk) {
      size_t iNextChunk = getBlockHead()->_iNextChunk;
 //
      _pMap->update(&getBlockHead()->_bNextChunk, false);
      _pMap->update(&getBlockHead()->_iDataLen, (size_t)0);
      _pMap->doUpdate(true);
 // ,
 // core
      deallocate(iNextChunk);
    }
    return HashMap::RT_OK;
  }

 //
  fn = iDataLen - fn;

  if (getBlockHead()->_bNextChunk) {
    tagChunkHead *pChunk = getChunkHead(getBlockHead()->_iNextChunk);

    while (true) {
      if (fn <= (pChunk->_iSize - sizeof(tagChunkHead))) {
 // chunk, chunk
        if (pChunk->_bNextChunk) {
          size_t iNextChunk = pChunk->_iNextChunk;
          _pMap->update(&pChunk->_bNextChunk, false);
          _pMap->doUpdate(true);
 // core, ,
          deallocate(iNextChunk);
        }
        return HashMap::RT_OK;
      }

 // 
      fn -= pChunk->_iSize - sizeof(tagChunkHead);

      if (pChunk->_bNextChunk) {
        pChunk = getChunkHead(pChunk->_iNextChunk);
      } else {
 // chunk, fn
        std::vector<size_t> chunks;
        int ret = allocateChunk(fn, chunks, vtData);
        if (ret != HashMap::RT_OK) {
 //
          return ret;
        }

        _pMap->update(&pChunk->_bNextChunk, true);
        _pMap->update(&pChunk->_iNextChunk, chunks[0]); // chunkchunk
        pChunk = getChunkHead(chunks[0]);
 // chunk, core,
 // chunk
        _pMap->update(&pChunk->_bNextChunk, false);
        _pMap->update(&pChunk->_iDataLen, (size_t)0);
        _pMap->doUpdate(true);

 // chunk
        return joinChunk(pChunk, chunks);
      }
    }
  } else {
 // chunk, fn
    std::vector<size_t> chunks;
    int ret = allocateChunk(fn, chunks, vtData);
    if (ret != HashMap::RT_OK) {
 //
      return ret;
    }

    _pMap->update(&getBlockHead()->_bNextChunk, true);
    _pMap->update(&getBlockHead()->_iNextChunk, chunks[0]); // chunkchunk
    tagChunkHead *pChunk = getChunkHead(chunks[0]);
 // chunk, core,
 // chunk
    _pMap->update(&pChunk->_bNextChunk, false);
    _pMap->update(&pChunk->_iDataLen, (size_t)0);
    _pMap->doUpdate(true);

 // chunk
    return joinChunk(pChunk, chunks);
  }

  return HashMap::RT_OK;
}

int HashMap::Block::joinChunk(tagChunkHead *pChunk,
                                const std::vector<size_t> chunks) {
  for (size_t i = 0; i < chunks.size(); ++i) {
    if (i == chunks.size() - 1) {
      _pMap->update(&pChunk->_bNextChunk, false);
      _pMap->doUpdate(true);
      return HashMap::RT_OK;
    } else {
      _pMap->update(&pChunk->_bNextChunk, true);
      _pMap->update(&pChunk->_iNextChunk, chunks[i + 1]);
      pChunk = getChunkHead(chunks[i + 1]);
      _pMap->update(&pChunk->_bNextChunk, false);
      _pMap->update(&pChunk->_iDataLen, (size_t)0);
      _pMap->doUpdate(true);
    }
  }

  return HashMap::RT_OK;
}

int HashMap::Block::allocateChunk(size_t fn, std::vector<size_t> &chunks,
                                    std::vector<HashMap::BlockData> &vtData) {
  assert(fn > 0);

  while (true) {
    size_t iAllocSize = fn;
 //
    size_t t =
        _pMap->_pDataAllocator->allocateChunk(_iHead, iAllocSize, vtData);
    if (t == 0) {
 // 
      _pMap->_pDataAllocator->deallocateMemBlock(chunks);
      chunks.clear();
      return HashMap::RT_NO_MEMORY;
    }

 //
    getChunkHead(t)->_iSize = iAllocSize;

    chunks.push_back(t);

 //
    if (fn <= (iAllocSize - sizeof(tagChunkHead))) {
      break;
    }

 //
    fn -= iAllocSize - sizeof(tagChunkHead);
  }

  return HashMap::RT_OK;
}

size_t HashMap::Block::getDataLen() {
  size_t n = 0;
  if (!getBlockHead()->_bNextChunk) {
    n += getBlockHead()->_iDataLen;
    return n;
  }

 //
  n += getBlockHead()->_iSize - sizeof(tagBlockHead);
  tagChunkHead *pChunk = getChunkHead(getBlockHead()->_iNextChunk);

  while (true) {
    if (pChunk->_bNextChunk) {
 //
      n += pChunk->_iSize - sizeof(tagChunkHead);
      pChunk = getChunkHead(pChunk->_iNextChunk);
    } else {
      n += pChunk->_iDataLen;
      break;
    }
  }

  return n;
}

////////////////////////////////////////////////////////

size_t HashMap::BlockAllocator::allocateMemBlock(
    size_t index, size_t &iAllocSize, std::vector<HashMap::BlockData> &vtData) {
  void *pAddr = _pChunkAllocator->allocate(iAllocSize, iAllocSize);
  if (pAddr == NULL) {
    size_t ret = _pMap->eraseExcept(0, vtData);
    if (ret == 0)
 return 0; // goto begin;
  }

 // MemBlock,
  size_t iAddr = _pMap->getRelative(pAddr);
  Block block(_pMap, iAddr);
  block.makeNew(index, iAllocSize);

  _pMap->incChunkCount();

  return iAddr;
}

size_t
HashMap::BlockAllocator::allocateChunk(size_t iAddr, size_t &iAllocSize,
                                         std::vector<HashMap::BlockData> &vtData) {
  void *pAddr = _pChunkAllocator->allocate(iAllocSize, iAllocSize);

  if (pAddr == NULL) {
    size_t ret = _pMap->eraseExcept(iAddr, vtData);
    if (ret == 0)
 return 0; // goto begin;
  }

  _pMap->incChunkCount();

  return _pMap->getRelative(pAddr);
}

void HashMap::BlockAllocator::deallocateMemBlock(const std::vector<size_t> &v) {
  for (size_t i = 0; i < v.size(); i++) {
    _pChunkAllocator->deallocate(_pMap->getAbsolute(v[i]));
    _pMap->delChunkCount();
  }
}

void HashMap::BlockAllocator::deallocateMemBlock(size_t v) {
  _pChunkAllocator->deallocate(_pMap->getAbsolute(v));
  _pMap->delChunkCount();
}

///////////////////////////////////////////////////////////////////

HashMap::HashMapLockItem::HashMapLockItem(HashMap *pMap, size_t iAddr)
    : _pMap(pMap), _iAddr(iAddr) {}

HashMap::HashMapLockItem::HashMapLockItem(const HashMapLockItem &mcmdi)
    : _pMap(mcmdi._pMap), _iAddr(mcmdi._iAddr) {}

HashMap::HashMapLockItem &
HashMap::HashMapLockItem::operator=(const HashMap::HashMapLockItem &mcmdi) {
  if (this != &mcmdi) {
    _pMap = mcmdi._pMap;
    _iAddr = mcmdi._iAddr;
  }
  return (*this);
}

bool HashMap::HashMapLockItem::operator==(
    const HashMap::HashMapLockItem &mcmdi) {
  return _pMap == mcmdi._pMap && _iAddr == mcmdi._iAddr;
}

bool HashMap::HashMapLockItem::operator!=(
    const HashMap::HashMapLockItem &mcmdi) {
  return _pMap != mcmdi._pMap || _iAddr != mcmdi._iAddr;
}

bool HashMap::HashMapLockItem::isDirty() {
  Block block(_pMap, _iAddr);
  return block.isDirty();
}

bool HashMap::HashMapLockItem::isOnlyKey() {
  Block block(_pMap, _iAddr);
  return block.isOnlyKey();
}

time_t HashMap::HashMapLockItem::getSyncTime() {
  Block block(_pMap, _iAddr);
  return block.getSyncTime();
}

int HashMap::HashMapLockItem::get(std::string &k, std::string &v) {
  std::string s;

  Block block(_pMap, _iAddr);

  int ret = block.get(s);
  if (ret != HashMap::RT_OK) {
    return ret;
  }

  try {
    PackOut po(s.c_str(), s.length());
    po >> k;
    if (!block.isOnlyKey()) {
      po >> v;
    } else {
      v = "";
      return HashMap::RT_ONLY_KEY;
    }
  } catch (std::exception&ex) {
    return HashMap::RT_EXCEPTION_ERR;
  }

  return HashMap::RT_OK;
}

int HashMap::HashMapLockItem::get(std::string &k) {
  std::string s;

  Block block(_pMap, _iAddr);

  int ret = block.get(s);
  if (ret != HashMap::RT_OK) {
    return ret;
  }

  try {
    PackOut po(s.c_str(), s.length());
    po >> k;
  } catch (std::exception&ex) {
    return HashMap::RT_EXCEPTION_ERR;
  }

  return HashMap::RT_OK;
}

int HashMap::HashMapLockItem::set(const std::string &k, const std::string &v,
                                    std::vector<HashMap::BlockData> &vtData) {
  Block block(_pMap, _iAddr);

  PackIn pi;
  pi << k;
  pi << v;

  return block.set(pi.topacket().c_str(), pi.topacket().length(), false,
                   vtData);
}

int HashMap::HashMapLockItem::set(const std::string &k,
                                    std::vector<HashMap::BlockData> &vtData) {
  Block block(_pMap, _iAddr);

  PackIn pi;
  pi << k;

  return block.set(pi.topacket().c_str(), pi.topacket().length(), true, vtData);
}

bool HashMap::HashMapLockItem::equal(const std::string &k, std::string &v, int &ret) {
  std::string k1;
  ret = get(k1, v);

  if ((ret == HashMap::RT_OK || ret == HashMap::RT_ONLY_KEY) && k == k1) {
    return true;
  }

  return false;
}

bool HashMap::HashMapLockItem::equal(const std::string &k, int &ret) {
  std::string k1;
  ret = get(k1);

  if (ret == HashMap::RT_OK && k == k1) {
    return true;
  }

  return false;
}

void HashMap::HashMapLockItem::nextItem(int iType) {
  Block block(_pMap, _iAddr);

  if (iType == HashMapLockIterator::IT_BLOCK) {
    size_t index = block.getBlockHead()->_iIndex;

 // block
    if (block.nextBlock()) {
      _iAddr = block.getHead();
      return;
    }

    index += 1;

    while (index < _pMap->_hash.size()) {
 // hash
      if (_pMap->item(index)->_iBlockAddr == 0) {
        ++index;
        continue;
      }

      _iAddr = _pMap->item(index)->_iBlockAddr;
      return;
    }

     _iAddr = 0;  // reset
  } else if (iType == HashMapLockIterator::IT_SET) {
    _iAddr = block.getBlockHead()->_iSetNext;
  } else if (iType == HashMapLockIterator::IT_GET) {
    _iAddr = block.getBlockHead()->_iGetNext;
  }
}

void HashMap::HashMapLockItem::prevItem(int iType) {
  Block block(_pMap, _iAddr);

  if (iType == HashMapLockIterator::IT_BLOCK) {
    size_t index = block.getBlockHead()->_iIndex;
    if (block.prevBlock()) {
      _iAddr = block.getHead();
      return;
    }

    while (index > 0) {
 // hash
      if (_pMap->item(index - 1)->_iBlockAddr == 0) {
        --index;
        continue;
      }

 //
      Block tmp(_pMap, _pMap->item(index - 1)->_iBlockAddr);
      _iAddr = tmp.getLastBlockHead();

      return;
    }

     _iAddr = 0;  // reset
  } else if (iType == HashMapLockIterator::IT_SET) {
    _iAddr = block.getBlockHead()->_iSetPrev;
  } else if (iType == HashMapLockIterator::IT_GET) {
    _iAddr = block.getBlockHead()->_iGetPrev;
  }
}

///////////////////////////////////////////////////////////////////

HashMap::HashMapLockIterator::HashMapLockIterator()
    : _pMap(NULL), _iItem(NULL, 0), _iType(IT_BLOCK), _iOrder(IT_NEXT) {}

HashMap::HashMapLockIterator::HashMapLockIterator(HashMap *pMap,
                                                    size_t iAddr, int iType,
                                                    int iOrder)
    : _pMap(pMap), _iItem(_pMap, iAddr), _iType(iType), _iOrder(iOrder) {}

HashMap::HashMapLockIterator::HashMapLockIterator(
    const HashMapLockIterator &it)
    : _pMap(it._pMap), _iItem(it._iItem), _iType(it._iType),
      _iOrder(it._iOrder) {}

HashMap::HashMapLockIterator &
HashMap::HashMapLockIterator::operator=(const HashMapLockIterator &it) {
  if (this != &it) {
    _pMap = it._pMap;
    _iItem = it._iItem;
    _iType = it._iType;
    _iOrder = it._iOrder;
  }

  return (*this);
}

bool HashMap::HashMapLockIterator::operator==(
    const HashMapLockIterator &mcmi) {
  if (_iItem.getAddr() != 0 || mcmi._iItem.getAddr() != 0) {
    return _pMap == mcmi._pMap && _iItem == mcmi._iItem &&
           _iType == mcmi._iType && _iOrder == mcmi._iOrder;
  }

  return _pMap == mcmi._pMap;
}

bool HashMap::HashMapLockIterator::operator!=(
    const HashMapLockIterator &mcmi) {
  if (_iItem.getAddr() != 0 || mcmi._iItem.getAddr() != 0) {
    return _pMap != mcmi._pMap || _iItem != mcmi._iItem ||
           _iType != mcmi._iType || _iOrder != mcmi._iOrder;
  }

  return _pMap != mcmi._pMap;
}

HashMap::HashMapLockIterator &HashMap::HashMapLockIterator::operator++() {
  if (_iOrder == IT_NEXT) {
    _iItem.nextItem(_iType);
  } else {
    _iItem.prevItem(_iType);
  }
  return (*this);
}

HashMap::HashMapLockIterator HashMap::HashMapLockIterator::operator++(int) {
  HashMapLockIterator it(*this);

  if (_iOrder == IT_NEXT) {
    _iItem.nextItem(_iType);
  } else {
    _iItem.prevItem(_iType);
  }

  return it;
}

///////////////////////////////////////////////////////////////////

HashMap::HashMapItem::HashMapItem(HashMap *pMap, size_t iIndex)
    : _pMap(pMap), _iIndex(iIndex) {}

HashMap::HashMapItem::HashMapItem(const HashMapItem &mcmdi)
    : _pMap(mcmdi._pMap), _iIndex(mcmdi._iIndex) {}

HashMap::HashMapItem &
HashMap::HashMapItem::operator=(const HashMap::HashMapItem &mcmdi) {
  if (this != &mcmdi) {
    _pMap = mcmdi._pMap;
    _iIndex = mcmdi._iIndex;
  }
  return (*this);
}

bool HashMap::HashMapItem::operator==(const HashMap::HashMapItem &mcmdi) {
  return _pMap == mcmdi._pMap && _iIndex == mcmdi._iIndex;
}

bool HashMap::HashMapItem::operator!=(const HashMap::HashMapItem &mcmdi) {
  return _pMap != mcmdi._pMap || _iIndex != mcmdi._iIndex;
}

void HashMap::HashMapItem::get(std::vector<HashMap::BlockData> &vtData) {
  size_t iAddr = _pMap->item(_iIndex)->_iBlockAddr;

  while (iAddr != 0) {
    Block block(_pMap, iAddr);
    HashMap::BlockData data;

    int ret = block.getBlockData(data);
    if (ret == HashMap::RT_OK) {
      vtData.push_back(data);
    }

    iAddr = block.getBlockHead()->_iBlockNext;
  }
}

void HashMap::HashMapItem::nextItem() {
  if (_iIndex == (size_t)(-1)) {
    return;
  }

  if (_iIndex >= _pMap->getHashCount() - 1) {
    _iIndex = (size_t)(-1);
    return;
  }
  _iIndex++;
}

int HashMap::HashMapItem::setDirty() {
  if (_pMap->getMapHead()._bReadOnly)
    return RT_READONLY;

  size_t iAddr = _pMap->item(_iIndex)->_iBlockAddr;

  while (iAddr != 0) {
    Block block(_pMap, iAddr);

    if (!block.isOnlyKey()) {
      _pMap->doUpdate();

      block.setDirty(true);
      block.refreshSetList();
    }

    iAddr = block.getBlockHead()->_iBlockNext;
  }

  return RT_OK;
}

///////////////////////////////////////////////////////////////////

HashMap::HashMapIterator::HashMapIterator() : _pMap(NULL), _iItem(NULL, 0) {}

HashMap::HashMapIterator::HashMapIterator(HashMap *pMap, size_t iIndex)
    : _pMap(pMap), _iItem(_pMap, iIndex) {}

HashMap::HashMapIterator::HashMapIterator(const HashMapIterator &it)
    : _pMap(it._pMap), _iItem(it._iItem) {}

HashMap::HashMapIterator &
HashMap::HashMapIterator::operator=(const HashMapIterator &it) {
  if (this != &it) {
    _pMap = it._pMap;
    _iItem = it._iItem;
  }

  return (*this);
}

bool HashMap::HashMapIterator::operator==(const HashMapIterator &mcmi) {
  if (_iItem.getIndex() != -1 || mcmi._iItem.getIndex() != -1) {
    return _pMap == mcmi._pMap && _iItem == mcmi._iItem;
  }

  return _pMap == mcmi._pMap;
}

bool HashMap::HashMapIterator::operator!=(const HashMapIterator &mcmi) {
  if (_iItem.getIndex() != -1 || mcmi._iItem.getIndex() != -1) {
    return _pMap != mcmi._pMap || _iItem != mcmi._iItem;
  }

  return _pMap != mcmi._pMap;
}

HashMap::HashMapIterator &HashMap::HashMapIterator::operator++() {
  _iItem.nextItem();
  return (*this);
}

HashMap::HashMapIterator HashMap::HashMapIterator::operator++(int) {
  HashMapIterator it(*this);
  _iItem.nextItem();
  return it;
}

//////////////////////////////////////////////////////////////////////////////////

void HashMap::init(void *pAddr) {
  _pHead = static_cast<tagMapHead *>(pAddr);
  _pstModifyHead = static_cast<tagModifyHead *>(
      (void *)((char *)pAddr + sizeof(tagMapHead)));
}

void HashMap::initDataBlockSize(size_t iMinDataSize, size_t iMaxDataSize,
                                  float fFactor) {
  _iMinDataSize = iMinDataSize;
  _iMaxDataSize = iMaxDataSize;
  _fFactor = fFactor;
}

void HashMap::create(void *pAddr, size_t iSize) {
  if (sizeof(tagHashItem) * 1 + sizeof(tagMapHead) + sizeof(tagModifyHead) +
          sizeof(MemMultiChunkAllocator::tagChunkAllocatorHead) + 10 >
      iSize) {
    throw HashMapException("[HashMap::create] mem size not enougth.");
  }

  if (_iMinDataSize == 0 || _iMaxDataSize == 0 || _fFactor < 1.0) {
    throw HashMapException("[HashMap::create] init data size error:" +
                              Common::tostr(_iMinDataSize) + "|" +
                              Common::tostr(_iMaxDataSize) + "|" +
                              Common::tostr(_fFactor));
  }

  init(pAddr);

  _pHead->_cMaxVersion = MAX_VERSION;
  _pHead->_cMinVersion = MIN_VERSION;
  _pHead->_bReadOnly = false;
  _pHead->_bAutoErase = true;
  _pHead->_cEraseMode = ERASEBYGET;
  _pHead->_iMemSize = iSize;
  _pHead->_iMinDataSize = _iMinDataSize;
  _pHead->_iMaxDataSize = _iMaxDataSize;
  _pHead->_fFactor = _fFactor;
  _pHead->_fRadio = _fRadio;
  _pHead->_iElementCount = 0;
  _pHead->_iEraseCount = 10;
  _pHead->_iSetHead = 0;
  _pHead->_iSetTail = 0;
  _pHead->_iGetHead = 0;
  _pHead->_iGetTail = 0;
  _pHead->_iDirtyCount = 0;
  _pHead->_iDirtyTail = 0;
 _pHead->_iSyncTime = 60 * 10; // _pHead->_iUsedChunk = 0;
  _pHead->_iGetCount = 0;
  _pHead->_iHitCount = 0;
  _pHead->_iBackupTail = 0;
  _pHead->_iSyncTail = 0;

 // block
  size_t iBlockSize = (_pHead->_iMinDataSize + _pHead->_iMaxDataSize) / 2 +
                      sizeof(Block::tagBlockHead); // Hash
  size_t iHashCount =
      (iSize - sizeof(MemChunkAllocator::tagChunkAllocatorHead)) /
      ((size_t)(iBlockSize * _fRadio) + sizeof(tagHashItem));
 // hash
  iHashCount = getMinPrimeNumber(iHashCount);

  void *pHashAddr = (char *)_pHead + sizeof(tagMapHead) + sizeof(tagModifyHead);

  size_t iHashMemSize = MemVector<tagHashItem>::CalcMemSize(iHashCount);
  _hash.Create(pHashAddr, iHashMemSize);

  void *pDataAddr = (char *)pHashAddr + _hash.GetMemSize();

  _pDataAllocator->create(
      pDataAddr, iSize - ((char *)pDataAddr - (char *)_pHead),
      sizeof(Block::tagBlockHead) + _pHead->_iMinDataSize,
      sizeof(Block::tagBlockHead) + _pHead->_iMaxDataSize, _pHead->_fFactor);
}

void HashMap::connect(void *pAddr, size_t iSize) {
  init(pAddr);

  if (_pHead->_cMaxVersion != MAX_VERSION ||
      _pHead->_cMinVersion != MIN_VERSION) {
    std::ostringstream os;
    os << (int)_pHead->_cMaxVersion << "." << (int)_pHead->_cMinVersion
       << " != " << ((int)MAX_VERSION) << "." << ((int)MIN_VERSION);
    throw HashMapException(
        "[HashMap::connect] hash map version not equal:" + os.str() +
        " (data != code)");
  }

  if (_pHead->_iMemSize != iSize) {
    throw HashMapException("[HashMap::connect] hash map size not equal:" +
                              Common::tostr(_pHead->_iMemSize) +
                              "!=" + Common::tostr(iSize));
  }

  void *pHashAddr = (char *)_pHead + sizeof(tagMapHead) + sizeof(tagModifyHead);
  _hash.Connect(pHashAddr);

  void *pDataAddr = (char *)pHashAddr + _hash.GetMemSize();

  _pDataAllocator->connect(pDataAddr);

  _iMinDataSize = _pHead->_iMinDataSize;
  _iMaxDataSize = _pHead->_iMaxDataSize;
  _fFactor = _pHead->_fFactor;
  _fRadio = _pHead->_fRadio;
}

int HashMap::append(void *pAddr, size_t iSize) {
  if (iSize <= _pHead->_iMemSize) {
    return -1;
  }

  init(pAddr);

  if (_pHead->_cMaxVersion != MAX_VERSION ||
      _pHead->_cMinVersion != MIN_VERSION) {
    std::ostringstream os;
    os << (int)_pHead->_cMaxVersion << "." << (int)_pHead->_cMinVersion
       << " != " << ((int)MAX_VERSION) << "." << ((int)MIN_VERSION);
    throw HashMapException(
        "[HashMap::append] hash map version not equal:" + os.str() +
        " (data != code)");
  }

  _pHead->_iMemSize = iSize;

  void *pHashAddr = (char *)_pHead + sizeof(tagMapHead) + sizeof(tagModifyHead);
  _hash.Connect(pHashAddr);

  void *pDataAddr = (char *)pHashAddr + _hash.GetMemSize();
  _pDataAllocator->append(pDataAddr,
                          iSize - ((size_t)pDataAddr - (size_t)pAddr));

  _iMinDataSize = _pHead->_iMinDataSize;
  _iMaxDataSize = _pHead->_iMaxDataSize;
  _fFactor = _pHead->_fFactor;
  _fRadio = _pHead->_fRadio;

  return 0;
}

void HashMap::clear() {
  assert(_pHead);

  _pHead->_iElementCount = 0;
  _pHead->_iSetHead = 0;
  _pHead->_iSetTail = 0;
  _pHead->_iGetHead = 0;
  _pHead->_iGetTail = 0;
  _pHead->_iDirtyCount = 0;
  _pHead->_iDirtyTail = 0;
  _pHead->_iUsedChunk = 0;
  _pHead->_iGetCount = 0;
  _pHead->_iHitCount = 0;
  _pHead->_iBackupTail = 0;
  _pHead->_iSyncTail = 0;

  _hash.Clear();

  _pDataAllocator->rebuild();
}

int HashMap::dump2file(const std::string &sFile) {
  FILE *fp = fopen(sFile.c_str(), "wb");
  if (fp == NULL) {
    return RT_DUMP_FILE_ERR;
  }

  size_t ret = fwrite((void *)_pHead, 1, _pHead->_iMemSize, fp);
  fclose(fp);

  if (ret == _pHead->_iMemSize) {
    return RT_OK;
  }
  return RT_DUMP_FILE_ERR;
}

int HashMap::load5file(const std::string &sFile) {
  FILE *fp = fopen(sFile.c_str(), "rb");
  if (fp == NULL) {
    return RT_LOAL_FILE_ERR;
  }
  fseek(fp, 0L, SEEK_END);
  size_t fs = ftell(fp);
  if (fs != _pHead->_iMemSize) {
    fclose(fp);
    return RT_LOAL_FILE_ERR;
  }

  fseek(fp, 0L, SEEK_SET);

  size_t iSize = 1024 * 1024 * 10;
  size_t iLen = 0;
  char *pBuffer = new char[iSize];
  bool bEof = false;
  while (true) {
    int ret = fread(pBuffer, 1, iSize, fp);
    if (ret != (int)iSize) {
      if (feof(fp)) {
        bEof = true;
      } else {
        fclose(fp);
        delete[] pBuffer;
        return RT_LOAL_FILE_ERR;
      }
    }
 //
    if (iLen == 0) {
      if (pBuffer[0] != MAX_VERSION || pBuffer[1] != MIN_VERSION) {
        fclose(fp);
        delete[] pBuffer;
        return RT_VERSION_MISMATCH_ERR;
      }
    }

    memcpy((char *)_pHead + iLen, pBuffer, ret);
    iLen += ret;
    if (bEof)
      break;
  }
  fclose(fp);
  delete[] pBuffer;
  if (iLen == _pHead->_iMemSize) {
    return RT_OK;
  }

  return RT_LOAL_FILE_ERR;
}

int HashMap::recover(size_t i, bool bRepair) {
  doUpdate();

  if (i >= _hash.size()) {
    return 0;
  }

  size_t e = 0;

check:
  size_t iAddr = item(i)->_iBlockAddr;

  Block block(this, iAddr);

  while (block.getHead() != 0) {
    BlockData data;
    int ret = block.getBlockData(data);
    if (ret != HashMap::RT_OK && ret != HashMap::RT_ONLY_KEY) {
 // block
      ++e;

      if (bRepair) {
        block.erase();
        goto check;
      }
    }

    if (!block.nextBlock()) {
      break;
    }
  }

  return e;
}

int HashMap::checkDirty(const std::string &k) {
  doUpdate();
  incGetCount();

  int ret = HashMap::RT_OK;
  size_t index = hashIndex(k);
  lock_iterator it = find(k, index, ret);
  if (ret != HashMap::RT_OK) {
    return ret;
  }

 //
  if (it == end()) {
    return HashMap::RT_NO_DATA;
  }

 // Key
  if (it->isOnlyKey()) {
    return HashMap::RT_ONLY_KEY;
  }

  Block block(this, it->getAddr());
  if (block.isDirty()) {
    return HashMap::RT_DIRTY_DATA;
  }

  return HashMap::RT_OK;
}

int HashMap::setDirty(const std::string &k) {
  doUpdate();

  if (_pHead->_bReadOnly)
    return RT_READONLY;

  incGetCount();

  int ret = HashMap::RT_OK;
  size_t index = hashIndex(k);
  lock_iterator it = find(k, index, ret);
  if (ret != HashMap::RT_OK) {
    return ret;
  }

 // Key
  if (it == end()) {
    return HashMap::RT_NO_DATA;
  }

 // Key
  if (it->isOnlyKey()) {
    return HashMap::RT_ONLY_KEY;
  }

  Block block(this, it->getAddr());
  block.setDirty(true);
  block.refreshSetList();

  return HashMap::RT_OK;
}

int HashMap::setDirtyAfterSync(const std::string &k) {
  doUpdate();

  if (_pHead->_bReadOnly)
    return RT_READONLY;

  incGetCount();

  int ret = HashMap::RT_OK;
  size_t index = hashIndex(k);
  lock_iterator it = find(k, index, ret);
  if (ret != HashMap::RT_OK) {
    return ret;
  }

 // Key
  if (it == end()) {
    return HashMap::RT_NO_DATA;
  }

 // Key
  if (it->isOnlyKey()) {
    return HashMap::RT_ONLY_KEY;
  }

  Block block(this, it->getAddr());
  block.setDirty(true);
  if (_pHead->_iDirtyTail == block.getBlockHead()->_iSetPrev) {
    _pHead->_iDirtyTail = block.getHead();
  }

  return HashMap::RT_OK;
}

int HashMap::setClean(const std::string &k) {
  doUpdate();

  if (_pHead->_bReadOnly)
    return RT_READONLY;

  incGetCount();

  int ret = HashMap::RT_OK;
  size_t index = hashIndex(k);
  lock_iterator it = find(k, index, ret);
  if (ret != HashMap::RT_OK) {
    return ret;
  }

 // Key
  if (it == end()) {
    return HashMap::RT_NO_DATA;
  }

 // Key
  if (it->isOnlyKey()) {
    return HashMap::RT_ONLY_KEY;
  }

  Block block(this, it->getAddr());
  block.setDirty(false);
  block.refreshSetList();

  doUpdate(true);

  return HashMap::RT_OK;
}

int HashMap::get(const std::string &k, std::string &v, time_t &iSyncTime) {
  doUpdate();
  incGetCount();

  int ret = HashMap::RT_OK;

  size_t index = hashIndex(k);
  lock_iterator it = find(k, index, v, ret);

  if (ret != HashMap::RT_OK && ret != HashMap::RT_ONLY_KEY) {
    return ret;
  }

 //
  if (it == end()) {
    return HashMap::RT_NO_DATA;
  }

 // Key
  if (it->isOnlyKey()) {
    return HashMap::RT_ONLY_KEY;
  }

  Block block(this, it->getAddr());
  iSyncTime = block.getSyncTime();

 // get
  if (!_pHead->_bReadOnly) {
    block.refreshGetList();
  }
  return HashMap::RT_OK;
}

int HashMap::get(const std::string &k, std::string &v) {
  time_t iSyncTime;
  return get(k, v, iSyncTime);
}

int HashMap::set(const std::string &k, const std::string &v, bool bDirty,
                   std::vector<BlockData> &vtData) {
  doUpdate();
  incGetCount();

  if (_pHead->_bReadOnly)
    return RT_READONLY;

  int ret = HashMap::RT_OK;
  size_t index = hashIndex(k);
  lock_iterator it = find(k, index, ret);
  bool bNewBlock = false;

  if (ret != HashMap::RT_OK) {
    return ret;
  }

  if (it == end()) {
    PackIn pi;
    pi << k;
    pi << v;
    size_t iAllocSize = sizeof(Block::tagBlockHead) + pi.length();

 // 
    size_t iAddr = _pDataAllocator->allocateMemBlock(index, iAllocSize, vtData);
    if (iAddr == 0) {
      return HashMap::RT_NO_MEMORY;
    }

    it = HashMapLockIterator(this, iAddr, HashMapLockIterator::IT_BLOCK,
                             HashMapLockIterator::IT_NEXT);
    bNewBlock = true;
  }

  ret = it->set(k, v, vtData);
  if (ret != HashMap::RT_OK) {
 // ,
    if (bNewBlock) {
      Block block(this, it->getAddr());
      block.erase();
    }
    return ret;
  }

  Block block(this, it->getAddr());
  if (bNewBlock) {
    block.setSyncTime(time(NULL));
  }
  block.setDirty(bDirty);
  block.refreshSetList();

  return HashMap::RT_OK;
}

int HashMap::set(const std::string &k, std::vector<BlockData> &vtData) {
  doUpdate();
  incGetCount();

  if (_pHead->_bReadOnly)
    return RT_READONLY;

  int ret = HashMap::RT_OK;
  size_t index = hashIndex(k);
  lock_iterator it = find(k, index, ret);
  bool bNewBlock = false;

  if (ret != HashMap::RT_OK) {
    return ret;
  }

  if (it == end()) {
    PackIn pi;
    pi << k;
    size_t iAllocSize = sizeof(Block::tagBlockHead) + pi.length();

 // 
    size_t iAddr = _pDataAllocator->allocateMemBlock(index, iAllocSize, vtData);
    if (iAddr == 0) {
      return HashMap::RT_NO_MEMORY;
    }

    it = HashMapLockIterator(this, iAddr, HashMapLockIterator::IT_BLOCK,
                             HashMapLockIterator::IT_NEXT);
    bNewBlock = true;
  }

  ret = it->set(k, vtData);
  if (ret != HashMap::RT_OK) {
 // ,
    if (bNewBlock) {
      Block block(this, it->getAddr());
      block.erase();
    }
    return ret;
  }

  Block block(this, it->getAddr());
  if (bNewBlock) {
    block.setSyncTime(time(NULL));
  }
  block.refreshSetList();

  return HashMap::RT_OK;
}

int HashMap::del(const std::string &k, BlockData &data) {
  doUpdate();
  incGetCount();

  if (_pHead->_bReadOnly)
    return RT_READONLY;

  int ret = HashMap::RT_OK;
  size_t index = hashIndex(k);

  data._key = k;

  lock_iterator it = find(k, index, data._value, ret);
  if (ret != HashMap::RT_OK && ret != HashMap::RT_ONLY_KEY) {
    return ret;
  }

  if (it == end()) {
    return HashMap::RT_NO_DATA;
  }

  Block block(this, it->getAddr());
  ret = block.getBlockData(data);
  block.erase();

  return ret;
}

int HashMap::erase(int radio, BlockData &data, bool bCheckDirty) {
  doUpdate();

  if (_pHead->_bReadOnly)
    return RT_READONLY;

  if (radio <= 0)
    radio = 1;
  if (radio >= 100)
    radio = 100;

  size_t iAddr = _pHead->_iGetTail;
 //
  if (iAddr == 0) {
    return RT_OK;
  }

 //
  if ((_pHead->_iUsedChunk * 100. / allBlockChunkCount()) < radio) {
    return RT_OK;
  }

  Block block(this, iAddr);
  if (bCheckDirty) {
    if (block.isDirty()) {
      if (_pHead->_iDirtyTail == 0) {
        _pHead->_iDirtyTail = iAddr;
      } // get
      if (_pHead->_iGetHead == iAddr) {
 //
        return RT_OK;
      }
      if (block._pMap->_pHead->_iBackupTail == block._iHead) {
        update(&block._pMap->_pHead->_iBackupTail,
               block.getBlockHead()->_iGetPrev);
      } // GetTail
      update(&_pHead->_iGetTail, block.getBlockHead()->_iGetPrev); // Get
      update(&block.getBlockHead(block.getBlockHead()->_iGetPrev)->_iGetNext,
             (size_t)0);
      update(&block.getBlockHead()->_iGetPrev, (size_t)0); // Get
      update(&block.getBlockHead()->_iGetNext, _pHead->_iGetHead);
      update(&block.getBlockHead(_pHead->_iGetHead)->_iGetPrev, iAddr);
      update(&_pHead->_iGetHead, iAddr);

      doUpdate(true);

      return RT_DIRTY_DATA;
    }
  }
  int ret = block.getBlockData(data);
  block.erase();
  if (ret == HashMap::RT_OK) {
    return HashMap::RT_ERASE_OK;
  }
  return ret;
}

void HashMap::sync() {
  doUpdate();

  _pHead->_iSyncTail = _pHead->_iDirtyTail;
}

int HashMap::sync(time_t iNowTime, BlockData &data) {
  doUpdate();

  size_t iAddr = _pHead->_iSyncTail;

 // RT_OK
  if (iAddr == 0) {
    return RT_OK;
  }

  Block block(this, iAddr);

  _pHead->_iSyncTail = block.getBlockHead()->_iSetPrev;

 //
  if (!block.isDirty()) {
    if (_pHead->_iDirtyTail == iAddr) {
      _pHead->_iDirtyTail = block.getBlockHead()->_iSetPrev;
    }
    return RT_NONEED_SYNC;
  }

  int ret = block.getBlockData(data);
  if (ret != HashMap::RT_OK) {
 //
    if (_pHead->_iDirtyTail == iAddr) {
      _pHead->_iDirtyTail = block.getBlockHead()->_iSetPrev;
    }
    return ret;
  }

 // _pHead->_iSyncTime,
  if (_pHead->_iSyncTime + data._synct < iNowTime && block.isDirty()) {
    block.setDirty(false);
    block.setSyncTime(iNowTime);

    if (_pHead->_iDirtyTail == iAddr) {
      _pHead->_iDirtyTail = block.getBlockHead()->_iSetPrev;
    }

    return RT_NEED_SYNC;
  }

 // ,
  return RT_NONEED_SYNC;
}

void HashMap::backup(bool bForceFromBegin) {
  doUpdate();
  if (bForceFromBegin || _pHead->_iBackupTail == 0) {
 // Get,
 //
    _pHead->_iBackupTail = _pHead->_iGetTail;
  }
}

int HashMap::backup(BlockData &data) {
  doUpdate();

  size_t iAddr = _pHead->_iBackupTail;

 // RT_OK
  if (iAddr == 0) {
    return RT_OK;
  }

  Block block(this, iAddr);
  int ret = block.getBlockData(data);

 //
  _pHead->_iBackupTail = block.getBlockHead()->_iGetPrev;
  doUpdate(true);

  if (ret == HashMap::RT_OK) {
    return HashMap::RT_NEED_BACKUP;
  }
  return ret;
}

HashMap::lock_iterator HashMap::find(const std::string &k) {
  size_t index = hashIndex(k);
  int ret = HashMap::RT_OK;

  doUpdate();

  if (item(index)->_iBlockAddr == 0) {
    return end();
  }

  Block mb(this, item(index)->_iBlockAddr);
  while (true) {
    HashMapLockItem mcmdi(this, mb.getHead());
    if (mcmdi.equal(k, ret)) {
      incHitCount();
      return lock_iterator(this, mb.getHead(), lock_iterator::IT_BLOCK,
                           lock_iterator::IT_NEXT);
    }

    if (!mb.nextBlock()) {
      return end();
    }
  }

  return end();
}

HashMap::lock_iterator HashMap::begin() {
  doUpdate();

  for (size_t i = 0; i < _hash.size(); i++) {
    tagHashItem &hashItem = _hash[i];
    if (hashItem._iBlockAddr != 0) {
      return lock_iterator(this, hashItem._iBlockAddr, lock_iterator::IT_BLOCK,
                           lock_iterator::IT_NEXT);
    }
  }

  return end();
}

HashMap::lock_iterator HashMap::rbegin() {
  doUpdate();

  for (size_t i = _hash.size(); i > 0; i--) {
    tagHashItem &hashItem = _hash[i - 1];
    if (hashItem._iBlockAddr != 0) {
      Block block(this, hashItem._iBlockAddr);
      return lock_iterator(this, block.getLastBlockHead(),
                           lock_iterator::IT_BLOCK, lock_iterator::IT_PREV);
    }
  }

  return end();
}

HashMap::lock_iterator HashMap::beginSetTime() {
  doUpdate();
  return lock_iterator(this, _pHead->_iSetHead, lock_iterator::IT_SET,
                       lock_iterator::IT_NEXT);
}

HashMap::lock_iterator HashMap::rbeginSetTime() {
  doUpdate();
  return lock_iterator(this, _pHead->_iSetTail, lock_iterator::IT_SET,
                       lock_iterator::IT_PREV);
}

HashMap::lock_iterator HashMap::beginGetTime() {
  doUpdate();
  return lock_iterator(this, _pHead->_iGetHead, lock_iterator::IT_GET,
                       lock_iterator::IT_NEXT);
}

HashMap::lock_iterator HashMap::rbeginGetTime() {
  doUpdate();
  return lock_iterator(this, _pHead->_iGetTail, lock_iterator::IT_GET,
                       lock_iterator::IT_PREV);
}

HashMap::lock_iterator HashMap::beginDirty() {
  doUpdate();
  return lock_iterator(this, _pHead->_iDirtyTail, lock_iterator::IT_SET,
                       lock_iterator::IT_PREV);
}

HashMap::hash_iterator HashMap::hashBegin() {
  doUpdate();
  return hash_iterator(this, 0);
}

HashMap::hash_iterator HashMap::hashIndex(size_t iIndex) {
  doUpdate();
  return hash_iterator(this, iIndex);
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////

std::string HashMap::desc() {
  std::ostringstream s;
  {
    s << "[Version          = " << (int)_pHead->_cMaxVersion << "."
      << (int)_pHead->_cMinVersion << "]" << std::endl;
    s << "[ReadOnly         = " << _pHead->_bReadOnly << "]" << std::endl;
    s << "[AutoErase        = " << _pHead->_bAutoErase << "]" << std::endl;
    s << "[MemSize          = " << _pHead->_iMemSize << "]" << std::endl;
    s << "[Capacity         = " << _pDataAllocator->getCapacity() << "]"
      << std::endl;
    s << "[SingleBlockCount = " << Common::tostr(singleBlockChunkCount())
      << "]" << std::endl;
    s << "[AllBlockChunk    = " << allBlockChunkCount() << "]" << std::endl;
    s << "[UsedChunk        = " << _pHead->_iUsedChunk << "]" << std::endl;
    s << "[FreeChunk        = " << allBlockChunkCount() - _pHead->_iUsedChunk
      << "]" << std::endl;
    s << "[MinDataSize      = " << _pHead->_iMinDataSize << "]" << std::endl;
    s << "[MaxDataSize      = " << _pHead->_iMaxDataSize << "]" << std::endl;
    s << "[HashCount        = " << _hash.size() << "]" << std::endl;
    s << "[HashRadio        = " << _pHead->_fRadio << "]" << std::endl;
    s << "[ElementCount     = " << _pHead->_iElementCount << "]" << std::endl;
    s << "[SetHead          = " << _pHead->_iSetHead << "]" << std::endl;
    s << "[SetTail          = " << _pHead->_iSetTail << "]" << std::endl;
    s << "[GetHead          = " << _pHead->_iGetHead << "]" << std::endl;
    s << "[GetTail          = " << _pHead->_iGetTail << "]" << std::endl;
    s << "[DirtyTail        = " << _pHead->_iDirtyTail << "]" << std::endl;
    s << "[SyncTail         = " << _pHead->_iSyncTail << "]" << std::endl;
    s << "[SyncTime         = " << _pHead->_iSyncTime << "]" << std::endl;
    s << "[BackupTail       = " << _pHead->_iBackupTail << "]" << std::endl;
    s << "[DirtyCount       = " << _pHead->_iDirtyCount << "]" << std::endl;
    s << "[GetCount         = " << _pHead->_iGetCount << "]" << std::endl;
    s << "[HitCount         = " << _pHead->_iHitCount << "]" << std::endl;
    s << "[ModifyStatus     = " << (int)_pstModifyHead->_cModifyStatus << "]"
      << std::endl;
    s << "[ModifyIndex      = " << _pstModifyHead->_iNowIndex << "]" << std::endl;
    s << "[OnlyKeyCount     = " << _pHead->_iOnlyKeyCount << "]" << std::endl;
  }

  uint32_t iMaxHash;
  uint32_t iMinHash;
  float fAvgHash;

  analyseHash(iMaxHash, iMinHash, fAvgHash);
  {
    s << "[MaxHash          = " << iMaxHash << "]" << std::endl;
    s << "[MinHash          = " << iMinHash << "]" << std::endl;
    s << "[AvgHash          = " << fAvgHash << "]" << std::endl;
  }

  std::vector<MemChunk::tagChunkHead> vChunkHead =
      _pDataAllocator->getBlockDetail();

  s << "***********************************************************************"
       "**"
    << std::endl;
  s << "[DiffBlockCount   = " << vChunkHead.size() << "]" << std::endl;
  for (size_t i = 0; i < vChunkHead.size(); i++) {
    s << "[BlockSize        = " << vChunkHead[i]._iBlockSize << "]";
    s << "[BlockCount       = " << vChunkHead[i]._iBlockCount << "]";
    s << "[BlockAvailable   = " << vChunkHead[i]._blockAvailable << "]" << std::endl;
  }

  return s.str();
}

size_t HashMap::eraseExcept(size_t iNowAddr, std::vector<BlockData> &vtData) {
 //
  if (!_pHead->_bAutoErase)
    return 0;

  size_t n = _pHead->_iEraseCount;
  if (n == 0)
    n = 10;
  size_t d = n;

  while (d != 0) {
    size_t iAddr;

 //
    if (_pHead->_cEraseMode == HashMap::ERASEBYSET) {
      iAddr = _pHead->_iSetTail;
    } else {
      iAddr = _pHead->_iGetTail;
    }

    if (iAddr == 0) {
      break;
    }

    Block block(this, iAddr);

 // block, ,
    if (iNowAddr == iAddr) {
      if (_pHead->_cEraseMode == HashMap::ERASEBYSET) {
        iAddr = block.getBlockHead()->_iSetPrev;
      } else {
        iAddr = block.getBlockHead()->_iGetPrev;
      }
    }
    if (iAddr == 0) {
      break;
    }

    Block block1(this, iAddr);
    BlockData data;
    int ret = block1.getBlockData(data);
    if (ret == HashMap::RT_OK) {
      vtData.push_back(data);
      d--;
    } else if (ret == HashMap::RT_NO_DATA) {
      d--;
    }

 //
    block1.erase();
  }

  return n - d;
}

size_t HashMap::hashIndex(const std::string &k) {
  return _hashf(k) % _hash.size();
}

HashMap::lock_iterator HashMap::find(const std::string &k, size_t index,
                                         std::string &v, int &ret) {
  ret = HashMap::RT_OK;

  if (item(index)->_iBlockAddr == 0) {
    return end();
  }

  Block mb(this, item(index)->_iBlockAddr);
  while (true) {
    HashMapLockItem mcmdi(this, mb.getHead());
    if (mcmdi.equal(k, v, ret)) {
      incHitCount();
      return lock_iterator(this, mb.getHead(), lock_iterator::IT_BLOCK,
                           lock_iterator::IT_NEXT);
    }

    if (!mb.nextBlock()) {
      return end();
    }
  }

  return end();
}

HashMap::lock_iterator HashMap::find(const std::string &k, size_t index,
                                         int &ret) {
  ret = HashMap::RT_OK;

  if (item(index)->_iBlockAddr == 0) {
    return end();
  }

  Block mb(this, item(index)->_iBlockAddr);
  while (true) {
    HashMapLockItem mcmdi(this, mb.getHead());
    if (mcmdi.equal(k, ret)) {
      incHitCount();
      return lock_iterator(this, mb.getHead(), lock_iterator::IT_BLOCK,
                           lock_iterator::IT_NEXT);
    }

    if (!mb.nextBlock()) {
      return end();
    }
  }

  return end();
}

void HashMap::analyseHash(uint32_t &iMaxHash, uint32_t &iMinHash,
                            float &fAvgHash) {
  iMaxHash = 0;
  iMinHash = (uint32_t)-1;

  fAvgHash = 0;

  uint32_t n = 0;
  for (uint32_t i = 0; i < _hash.size(); i++) {
    iMaxHash = std::max(_hash[i]._iListCount, iMaxHash);
    iMinHash = std::min(_hash[i]._iListCount, iMinHash);
 // 0
    if (_hash[i]._iListCount != 0) {
      n++;
      fAvgHash += _hash[i]._iListCount;
    }
  }

  if (n != 0) {
    fAvgHash = fAvgHash / n;
  }
}

void HashMap::doUpdate(bool bUpdate) {
  if (bUpdate) {
    _pstModifyHead->_cModifyStatus = 2;
  }

 // ==1, copy, ,
  if (_pstModifyHead->_cModifyStatus == 1) {
    _pstModifyHead->_iNowIndex = 0;
    for (size_t i = 0;
         i < sizeof(_pstModifyHead->_stModifyData) / sizeof(tagModifyData);
         i++) {
      _pstModifyHead->_stModifyData[i]._iModifyAddr = 0;
      _pstModifyHead->_stModifyData[i]._cBytes = 0;
      _pstModifyHead->_stModifyData[i]._iModifyValue = 0;
    }
    _pstModifyHead->_cModifyStatus = 0;
  }
 // ==2, , copy,
 //
  else if (_pstModifyHead->_cModifyStatus == 2) {
    for (size_t i = 0; i < _pstModifyHead->_iNowIndex; i++) {
      if (_pstModifyHead->_stModifyData[i]._cBytes == sizeof(size_t)) {
        *(size_t *)((char *)_pHead +
                    _pstModifyHead->_stModifyData[i]._iModifyAddr) =
            _pstModifyHead->_stModifyData[i]._iModifyValue;
      }
#if __WORDSIZE == 64
      else if (_pstModifyHead->_stModifyData[i]._cBytes == sizeof(uint32_t)) {
        *(uint32_t *)((char *)_pHead +
                      _pstModifyHead->_stModifyData[i]._iModifyAddr) =
            (uint32_t)_pstModifyHead->_stModifyData[i]._iModifyValue;
      }
#endif
      else if (_pstModifyHead->_stModifyData[i]._cBytes == sizeof(bool)) {
        *(bool *)((char *)_pHead +
                  _pstModifyHead->_stModifyData[i]._iModifyAddr) =
            (bool)_pstModifyHead->_stModifyData[i]._iModifyValue;
      } else {
        assert(true);
      }
    }
    _pstModifyHead->_iNowIndex = 0;
    _pstModifyHead->_cModifyStatus = 0;
  }
 // ==0,
  else if (_pstModifyHead->_cModifyStatus == 0) {
    return;
  }
}

void HashMap::update(void *iModifyAddr, size_t iModifyValue) {
  _pstModifyHead->_cModifyStatus = 1;
  _pstModifyHead->_stModifyData[_pstModifyHead->_iNowIndex]._iModifyAddr =
      getRelative(iModifyAddr);
  _pstModifyHead->_stModifyData[_pstModifyHead->_iNowIndex]._iModifyValue =
      iModifyValue;
  _pstModifyHead->_stModifyData[_pstModifyHead->_iNowIndex]._cBytes =
      sizeof(iModifyValue);
  _pstModifyHead->_iNowIndex++;

  assert(_pstModifyHead->_iNowIndex <
         sizeof(_pstModifyHead->_stModifyData) / sizeof(tagModifyData));
}

#if __WORDSIZE == 64
void HashMap::update(void *iModifyAddr, uint32_t iModifyValue) {
  _pstModifyHead->_cModifyStatus = 1;
  _pstModifyHead->_stModifyData[_pstModifyHead->_iNowIndex]._iModifyAddr =
      getRelative(iModifyAddr);
  _pstModifyHead->_stModifyData[_pstModifyHead->_iNowIndex]._iModifyValue =
      iModifyValue;
  _pstModifyHead->_stModifyData[_pstModifyHead->_iNowIndex]._cBytes =
      sizeof(iModifyValue);
  _pstModifyHead->_iNowIndex++;

  assert(_pstModifyHead->_iNowIndex <
         sizeof(_pstModifyHead->_stModifyData) / sizeof(tagModifyData));
}
#endif

void HashMap::update(void *iModifyAddr, bool bModifyValue) {
  _pstModifyHead->_cModifyStatus = 1;
  _pstModifyHead->_stModifyData[_pstModifyHead->_iNowIndex]._iModifyAddr =
      getRelative(iModifyAddr);
  _pstModifyHead->_stModifyData[_pstModifyHead->_iNowIndex]._iModifyValue =
      bModifyValue;
  _pstModifyHead->_stModifyData[_pstModifyHead->_iNowIndex]._cBytes =
      sizeof(bModifyValue);
  _pstModifyHead->_iNowIndex++;

  assert(_pstModifyHead->_iNowIndex <
         sizeof(_pstModifyHead->_stModifyData) / sizeof(tagModifyData));
}

size_t HashMap::getMinPrimeNumber(size_t n) {
  while (true) {
    if (Common::isPrimeNumber(n)) {
      return n;
    }
    ++n;
  }
  return 3;
}

} // namespace tinylib
