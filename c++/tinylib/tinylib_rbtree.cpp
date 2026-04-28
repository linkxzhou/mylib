#include "tinylib_common.h"
#include "tinylib_rbtree.h"
#include <string.h>

namespace tinylib {

bool RBTree::Block::hasLeft() { return _pHead->_iLeftChild != 0; }

bool RBTree::Block::moveToLeft() {
  _iHead = getBlockHead()->_iLeftChild;
  _pHead = getBlockHead(_iHead);
  return _iHead != 0;
}

bool RBTree::Block::hasRight() { return _pHead->_iRightChild != 0; }

bool RBTree::Block::moveToRight() {
  _iHead = getBlockHead()->_iRightChild;
  _pHead = getBlockHead(_iHead);
  return _iHead != 0;
}

bool RBTree::Block::hasParent() { return _pHead->_iParent != 0; }

bool RBTree::Block::moveToParent() {
  _iHead = getBlockHead()->_iParent;
  _pHead = getBlockHead(_iHead);
  return _iHead != 0;
}

/*-----------------------------------------------------------
|     i            right
|   / \    ==>     /  \
|   a  right      i    y
|       / \           / \
|       b  y         a   b
 -----------------------------------------------------------*/

void RBTree::Block::rotateLeft(RBTree::Block::tagBlockHead *i,
                                 uint32_t iAddr) {
  assert(i != NULL);

  //    assert(iAddr == _pMap->getRelative(i));

  tagBlockHead *r = getBlockHead(i->_iRightChild);
  uint32_t iRAddr = i->_iRightChild;

  tagBlockHead *p = getBlockHead(i->_iParent);

  assert(r != NULL);

  _pMap->saveValue(&i->_iRightChild, r->_iLeftChild);
  if (r->_iLeftChild != 0) {
    _pMap->saveValue(&getBlockHead(r->_iLeftChild)->_iParent, iAddr);
  }

  _pMap->saveValue(&r->_iLeftChild, iAddr);
  _pMap->saveValue(&r->_iParent, i->_iParent);

  if (p != NULL) {
    if (iAddr == p->_iLeftChild) {
      _pMap->saveValue(&p->_iLeftChild, iRAddr);
    } else {
      _pMap->saveValue(&p->_iRightChild, iRAddr);
    }
  } else {
    _pMap->saveValue(&_pMap->_pHead->_iRootAddr, iRAddr);
  }

  _pMap->saveValue(&i->_iParent, iRAddr);
}

/*-----------------------------------------------------------
|         i           left
|       / \            / \
|    left  y   ==>    a   node
|   / \               / \
|  a   b             b   y
-----------------------------------------------------------*/
void RBTree::Block::rotateRight(RBTree::Block::tagBlockHead *i,
                                  uint32_t iAddr) {
  assert(i != NULL);
  //    assert(iAddr == _pMap->getRelative(i));

  tagBlockHead *l = getBlockHead(i->_iLeftChild);
  uint32_t iLAddr = i->_iLeftChild;

  tagBlockHead *p = getBlockHead(i->_iParent);

  assert(l != NULL);

  _pMap->saveValue(&i->_iLeftChild, l->_iRightChild);
  if (l->_iRightChild != 0) {
    _pMap->saveValue(&getBlockHead(l->_iRightChild)->_iParent, iAddr);
  }

  _pMap->saveValue(&l->_iRightChild, iAddr);
  _pMap->saveValue(&l->_iParent, i->_iParent);

  if (p != NULL) {
    if (iAddr == p->_iRightChild) {
      _pMap->saveValue(&p->_iRightChild, iLAddr);
    } else {
      _pMap->saveValue(&p->_iLeftChild, iLAddr);
    }
  } else {
    _pMap->saveValue(&_pMap->_pHead->_iRootAddr, iLAddr);
  }

  _pMap->saveValue(&i->_iParent, iLAddr);
}

void RBTree::Block::eraseFixUp(RBTree::Block::tagBlockHead *i,
                                 uint32_t iAddr,
                                 RBTree::Block::tagBlockHead *p,
                                 uint32_t iPAddr) {
  //    assert(iAddr == _pMap->getRelative(i));
  //    assert(iPAddr == _pMap->getRelative(p));

  tagBlockHead *o;
  uint32_t iOAddr;

  while (((!i || i->_iColor == BLACK)) &&
         i != getBlockHead(_pMap->_pHead->_iRootAddr)) {
    assert(p != NULL);

    if (p->_iLeftChild == iAddr) //_pMap->getRelative(i))
    {
      o = getBlockHead(p->_iRightChild);
      iOAddr = p->_iRightChild;

      if (o->_iColor == RED) {
        _pMap->saveValue(&o->_iColor, BLACK);
        _pMap->saveValue(&p->_iColor, RED);

        rotateLeft(p, iPAddr);

        o = getBlockHead(p->_iRightChild);
        iOAddr = p->_iRightChild;
      }

      if ((o->_iLeftChild == 0 ||
           getBlockHead(o->_iLeftChild)->_iColor == BLACK) &&
          (o->_iRightChild == 0 ||
           getBlockHead(o->_iRightChild)->_iColor == BLACK)) {
        _pMap->saveValue(&o->_iColor, RED);

        i = p;
        iAddr = iPAddr;

        p = getBlockHead(i->_iParent);
        iPAddr = i->_iParent;
      } else {
        if (o->_iRightChild == 0 ||
            getBlockHead(o->_iRightChild)->_iColor == BLACK) {
          _pMap->saveValue(&getBlockHead(o->_iLeftChild)->_iColor, BLACK);

          _pMap->saveValue(&o->_iColor, RED);

          rotateRight(o, iOAddr);

          o = getBlockHead(p->_iRightChild);
          iOAddr = p->_iRightChild;
        }

        _pMap->saveValue(&o->_iColor, p->_iColor);

        _pMap->saveValue(&p->_iColor, BLACK);

        _pMap->saveValue(&getBlockHead(o->_iRightChild)->_iColor, BLACK);

        rotateLeft(p, iPAddr);

        i = getBlockHead(_pMap->_pHead->_iRootAddr);
        iAddr = _pMap->_pHead->_iRootAddr;

        break;
      }
    } else {
      o = getBlockHead(p->_iLeftChild);
      iOAddr = p->_iLeftChild;

      if (o->_iColor == RED) {
        _pMap->saveValue(&o->_iColor, BLACK);

        _pMap->saveValue(&p->_iColor, RED);

        rotateRight(p, iPAddr);

        o = getBlockHead(p->_iLeftChild);
        iOAddr = p->_iLeftChild;
      }

      if ((o->_iLeftChild == 0 ||
           getBlockHead(o->_iLeftChild)->_iColor == BLACK) &&
          (o->_iRightChild == 0 ||
           getBlockHead(o->_iRightChild)->_iColor == BLACK)) {
        _pMap->saveValue(&o->_iColor, RED);

        i = p;
        iAddr = iPAddr;

        p = getBlockHead(i->_iParent);
        iPAddr = i->_iParent;
      } else {
        if (o->_iLeftChild == 0 ||
            getBlockHead(o->_iLeftChild)->_iColor == BLACK) {
          _pMap->saveValue(&getBlockHead(o->_iRightChild)->_iColor, BLACK);

          _pMap->saveValue(&o->_iColor, RED);

          rotateLeft(o, iOAddr);

          o = getBlockHead(p->_iLeftChild);
          iOAddr = p->_iLeftChild;
        }

        _pMap->saveValue(&o->_iColor, p->_iColor);

        _pMap->saveValue(&p->_iColor, BLACK);

        _pMap->saveValue(&getBlockHead(o->_iLeftChild)->_iColor, BLACK);

        rotateRight(p, iPAddr);

        i = getBlockHead(_pMap->_pHead->_iRootAddr);
        iAddr = _pMap->_pHead->_iRootAddr;

        break;
      }
    }
  }

  if (i) {
    _pMap->saveValue(&i->_iColor, BLACK);
  }
}

void RBTree::Block::erase(RBTree::Block::tagBlockHead *i, uint32_t iAddr) {
  assert(i != NULL);
  //    assert(iAddr == _pMap->getRelative(i));

  tagBlockHead *c = NULL;
  uint32_t iCAddr = 0;
  tagBlockHead *p = NULL;
  uint32_t iPAddr = 0;

  char color;

  if (i->_iLeftChild == 0) {
    c = getBlockHead(i->_iRightChild);
    iCAddr = i->_iRightChild;
  } else if (i->_iRightChild == 0) {
    c = getBlockHead(i->_iLeftChild);
    iCAddr = i->_iLeftChild;
  } else {
    tagBlockHead *old;
    uint32_t iOldAddr;
    tagBlockHead *left;

    old = i;
    iOldAddr = iAddr;

 //
    iAddr = i->_iRightChild;
    i = getBlockHead(i->_iRightChild);

    while ((left = getBlockHead(i->_iLeftChild)) != NULL) {
      iAddr = i->_iLeftChild;
      i = left;
    }

    c = getBlockHead(i->_iRightChild);
    iCAddr = i->_iRightChild;

    p = getBlockHead(i->_iParent);
    iPAddr = i->_iParent;

    color = i->_iColor;

    if (c != NULL) {
      _pMap->saveValue(&c->_iParent, iPAddr);
    }

    if (p != NULL) {
      if (p->_iLeftChild == iAddr) {
        _pMap->saveValue(&p->_iLeftChild, iCAddr);
      } else {
        _pMap->saveValue(&p->_iRightChild, iCAddr);
      }
    } else {
      _pMap->saveValue(&_pMap->_pHead->_iRootAddr, iCAddr);
    }

    if (i->_iParent == iOldAddr) {
      p = i;
      iPAddr = iAddr;
    }

    _pMap->saveValue(&i->_iParent, old->_iParent);
    _pMap->saveValue(&i->_iColor, old->_iColor);
    _pMap->saveValue(&i->_iRightChild, old->_iRightChild);
    _pMap->saveValue(&i->_iLeftChild, old->_iLeftChild);

    if (old->_iParent != 0) {
      tagBlockHead *op = getBlockHead(old->_iParent);
      if (op->_iLeftChild == iOldAddr) {
        _pMap->saveValue(&op->_iLeftChild, iAddr);
      } else {
        _pMap->saveValue(&op->_iRightChild, iAddr);
      }
    } else {
      _pMap->saveValue(&_pMap->_pHead->_iRootAddr, iAddr);
    }

    _pMap->saveValue(&getBlockHead(old->_iLeftChild)->_iParent, iAddr);
    if (old->_iRightChild) {
      _pMap->saveValue(&getBlockHead(old->_iRightChild)->_iParent, iAddr);
    }

    goto COLOR;
  }

  p = getBlockHead(i->_iParent);
  iPAddr = i->_iParent;

  color = i->_iColor;

  if (c != NULL) {
    _pMap->saveValue(&c->_iParent, iPAddr);
  }

  if (p != NULL) {
    if (p->_iLeftChild == iAddr) {
      _pMap->saveValue(&p->_iLeftChild, iCAddr);
    } else {
      _pMap->saveValue(&p->_iRightChild, iCAddr);
    }
  } else {
    _pMap->saveValue(&_pMap->_pHead->_iRootAddr, iCAddr);
  }

COLOR:
  if (color == BLACK) {
    eraseFixUp(c, iCAddr, p, iPAddr);
  }
}

void RBTree::Block::insertFixUp(RBTree::Block::tagBlockHead *i,
                                  uint32_t iAddr) {
  tagBlockHead *p = NULL;
  uint32_t iPAddr = 0;
  tagBlockHead *g = NULL;
  uint32_t iGAddr = 0;
  //    assert(iAddr == _pMap->getRelative(i));

  while ((p = getBlockHead(i->_iParent)) != NULL && p->_iColor == RED) {
    iPAddr = i->_iParent;
    g = getBlockHead(p->_iParent);
    iGAddr = p->_iParent;

    if (i->_iParent == g->_iLeftChild) {
      {
        tagBlockHead *u = getBlockHead(g->_iRightChild);
        if (u != NULL && u->_iColor == RED) {
          _pMap->saveValue(&u->_iColor, BLACK);

          _pMap->saveValue(&p->_iColor, BLACK);

          _pMap->saveValue(&g->_iColor, RED);

          i = g;
          iAddr = iGAddr;

          continue;
        }
      }

      if (p->_iRightChild == iAddr) {
        rotateLeft(p, iPAddr);

        tagBlockHead *t;
        uint32_t iTAddr;

        t = p;
        iTAddr = iPAddr;

        p = i;
        iPAddr = iAddr;

        i = t;
        iAddr = iTAddr;
      }

      _pMap->saveValue(&p->_iColor, BLACK);

      _pMap->saveValue(&g->_iColor, RED);

      rotateRight(g, iGAddr);
    } else {
      {
        tagBlockHead *u = getBlockHead(g->_iLeftChild);
        if (u != NULL && u->_iColor == RED) {
          _pMap->saveValue(&u->_iColor, BLACK);

          _pMap->saveValue(&p->_iColor, BLACK);

          _pMap->saveValue(&g->_iColor, RED);

          i = g;
          iAddr = iGAddr;
          continue;
        }
      }

      if (p->_iLeftChild == iAddr) {
        rotateRight(p, iPAddr);

        tagBlockHead *t;
        uint32_t iTAddr;

        t = p;
        iTAddr = iPAddr;

        p = i;
        iPAddr = iAddr;

        i = t;
        iAddr = iTAddr;
      }

      _pMap->saveValue(&p->_iColor, BLACK);

      _pMap->saveValue(&g->_iColor, RED);

      rotateLeft(g, iGAddr);
    }
  }

  _pMap->saveValue(&getBlockHead(_pMap->_pHead->_iRootAddr)->_iColor, BLACK);
}

void RBTree::Block::insertGetSetList(RBTree::Block::tagBlockHead *i) {
 // Set
  if (_pMap->_pHead->_iSetHead == 0) {
    assert(_pMap->_pHead->_iSetTail == 0);
    _pMap->saveValue(&_pMap->_pHead->_iSetHead, _iHead);
    _pMap->saveValue(&_pMap->_pHead->_iSetTail, _iHead);
  } else {

    assert(_pMap->_pHead->_iSetTail != 0);
    _pMap->saveValue(&i->_iSetNext, _pMap->_pHead->_iSetHead);
    _pMap->saveValue(&getBlockHead(_pMap->_pHead->_iSetHead)->_iSetPrev,
                     _iHead);
    _pMap->saveValue(&_pMap->_pHead->_iSetHead, _iHead);
  }

 // Get
  if (_pMap->_pHead->_iGetHead == 0) {
    assert(_pMap->_pHead->_iGetTail == 0);

    _pMap->saveValue(&_pMap->_pHead->_iGetHead, _iHead);
    _pMap->saveValue(&_pMap->_pHead->_iGetTail, _iHead);
  } else {
    assert(_pMap->_pHead->_iGetTail != 0);
    _pMap->saveValue(&i->_iGetNext, _pMap->_pHead->_iGetHead);
    _pMap->saveValue(&getBlockHead(_pMap->_pHead->_iGetHead)->_iGetPrev,
                     _iHead);
    _pMap->saveValue(&_pMap->_pHead->_iGetHead, _iHead);
  }
}

void RBTree::Block::insertRBTree(tagBlockHead *i, const std::string &k) {
  if (_pMap->_pHead->_iRootAddr == 0) {
    _pMap->saveValue(&_pMap->_pHead->_iRootAddr, _iHead);
  } else {
    Block last = _pMap->getLastBlock(k);

    assert(last.getBlockHead()->_iLeftChild == 0 ||
           last.getBlockHead()->_iRightChild == 0);

    _pMap->saveValue(&i->_iParent, last.getHead());

    BlockData data;

    int iRet = last.getBlockData(data);

    assert(iRet == RBTree::RT_OK || iRet == RBTree::RT_ONLY_KEY);

    if (_pMap->_lessf(k, data._key)) {
      _pMap->saveValue(&last.getBlockHead()->_iLeftChild, _iHead);
    } else if (_pMap->_lessf(data._key, k)) {
      _pMap->saveValue(&last.getBlockHead()->_iRightChild, _iHead);
    } else {
      assert(true);
    }
  }

 // 
  insertFixUp(i, _iHead);
}

int RBTree::Block::set(const std::string &k, const std::string &v, bool bNewBlock,
                         bool bOnlyKey, std::vector<RBTree::BlockData> &vtData) {
  PackIn pi;
  pi << k;

  if (!bOnlyKey) {
    pi << v;
  }

  const char *pData = pi.topacket().c_str();

  uint32_t iDataLen = pi.topacket().length();

 // chunk
  int ret = allocate(iDataLen, vtData);
  if (ret != RBTree::RT_OK) {
    return ret;
  }

  tagBlockHead *i = getBlockHead();

  uint32_t iUseSize = i->_iSize - sizeof(tagBlockHead);
 // chunk,
 // chunk
  if (!i->_bNextChunk) {
    memcpy(i->_cData, (char *)pData, iDataLen);
 // copy,
    i->_iDataLen = iDataLen;
  } else {
 // copyblock
    memcpy(i->_cData, (char *)pData, iUseSize);
 //
    uint32_t iLeftLen = iDataLen - iUseSize;
    uint32_t iCopyLen = iUseSize;

    tagChunkHead *pChunk = getChunkHead(i->_iNextChunk);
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

 // 
  if (bNewBlock) {
 //
    insertRBTree(i, k);

 // get/set
    insertGetSetList(i);

    _pMap->incDirtyCount();

    _pMap->incElementCount();
  }

  if (bOnlyKey) {
 //
    if (i->_bDirty) {
      _pMap->delDirtyCount();
    }

 // 
    i->_bDirty = false;

 // OnlyKey
    if (!i->_bOnlyKey) {
      _pMap->incOnlyKeyCount();
    }
  } else {
 //
    if (!i->_bDirty) {
      _pMap->incDirtyCount();
    }

 // 
    i->_bDirty = true;

 // OnlyKey
    if (i->_bOnlyKey) {
      _pMap->delOnlyKeyCount();
    }
  }

 // Key
  i->_bOnlyKey = bOnlyKey;

  return RBTree::RT_OK;
}

int RBTree::Block::getBlockData(RBTree::BlockData &data) {
  data._dirty = isDirty();
  data._synct = getSyncTime();

  std::string s;
  int ret = get(s);

  if (ret != RBTree::RT_OK) {
    return ret;
  }

  try {
    PackOut po(s.c_str(), s.length());
    po >> data._key;

 // Key
    if (!isOnlyKey()) {
      po >> data._value;
    } else {
      return RBTree::RT_ONLY_KEY;
    }
  } catch (std::exception &ex) {
    assert(false);
    ret = RBTree::RT_DECODE_ERR;
  }

  return ret;
}

int RBTree::Block::get(void *pData, uint32_t &iDataLen) {
  tagBlockHead *i = getBlockHead();

 // chunk,
 // chunk
  if (!i->_bNextChunk) {
    memcpy(pData, i->_cData, std::min(i->_iDataLen, iDataLen));
    iDataLen = i->_iDataLen;
    return RBTree::RT_OK;
  } else {
    uint32_t iUseSize = i->_iSize - sizeof(tagBlockHead);
    uint32_t iCopyLen = std::min(iUseSize, iDataLen); // copyblock
    memcpy(pData, i->_cData, iCopyLen);
    if (iDataLen < iUseSize) {
 return RBTree::RT_NOTALL_ERR; // copy
    }

 // copy
    uint32_t iHasLen = iCopyLen;
 //
    uint32_t iLeftLen = iDataLen - iCopyLen;

    tagChunkHead *pChunk = getChunkHead(i->_iNextChunk);
    while (iHasLen < iDataLen) {
      iUseSize = pChunk->_iSize - sizeof(tagChunkHead);
      if (!pChunk->_bNextChunk) {
 // copychunk
        uint32_t iCopyLen = std::min(pChunk->_iDataLen, iLeftLen);
        memcpy((char *)pData + iHasLen, pChunk->_cData, iCopyLen);
        iDataLen = iHasLen + iCopyLen;

        if (iLeftLen < pChunk->_iDataLen) {
 return RBTree::RT_NOTALL_ERR; // copy
        }

        return RBTree::RT_OK;
      } else {
        uint32_t iCopyLen = std::min(iUseSize, iLeftLen); // copychunk
        memcpy((char *)pData + iHasLen, pChunk->_cData, iCopyLen);
        if (iLeftLen <= iUseSize) {
          iDataLen = iHasLen + iCopyLen;
 return RBTree::RT_NOTALL_ERR; // copy
        } // copychunk
        iHasLen += iCopyLen;
        iLeftLen -= iCopyLen;

        pChunk = getChunkHead(pChunk->_iNextChunk);
      }
    }
  }

  return RBTree::RT_OK;
}

int RBTree::Block::get(std::string &s) {
  uint32_t iLen = getDataLen();

  char *cData = new char[iLen];
  uint32_t iGetLen = iLen;
  int ret = get(cData, iGetLen);
  if (ret == RBTree::RT_OK) {
    s.assign(cData, iGetLen);
  }

  delete[] cData;

  return ret;
}

void RBTree::Block::setDirty(bool b) {
  tagBlockHead *i = getBlockHead();

  if (i->_bDirty != b) {
    if (b) {
      _pMap->incDirtyCount();
    } else {
      _pMap->delDirtyCount();
    }

    _pMap->saveValue(&i->_bDirty, b);
  }
}

void RBTree::Block::deallocate() {
  tagBlockHead *i = getBlockHead();

  std::vector<uint32_t> v;
  v.push_back(_iHead);

  if (i->_bNextChunk) {
    deallocate(i->_iNextChunk);
  }

  _pMap->_pDataAllocator->deallocateMemBlock(v);
}

void RBTree::Block::makeNew(uint32_t iAllocSize) {
  tagBlockHead *i = getBlockHead();

  i->_iSize = iAllocSize;
  i->_iColor = RBTree::RED;
  i->_iParent = 0;
  i->_iLeftChild = 0;
  i->_iRightChild = 0;
  i->_iSetNext = 0;
  i->_iSetPrev = 0;
  i->_iGetNext = 0;
  i->_iGetPrev = 0;
  i->_iSyncTime = 0;
  i->_bNextChunk = false;
  i->_iDataLen = 0;
  i->_bDirty = true;
  i->_bOnlyKey = false;
}

void RBTree::Block::erase() {
  tagBlockHead *i = getBlockHead();

 /////////////////////
  erase(i, _iHead);

 ////////////////
  if (_pMap->_pHead->_iDirtyTail == _iHead) {
    _pMap->saveValue(&_pMap->_pHead->_iDirtyTail, i->_iSetPrev);
  }

 ////////////////
  if (_pMap->_pHead->_iSyncTail == _iHead) {
    _pMap->saveValue(&_pMap->_pHead->_iSyncTail, i->_iSetPrev);
  }

 ////////////////
  if (_pMap->_pHead->_iBackupTail == _iHead) {
    _pMap->saveValue(&_pMap->_pHead->_iBackupTail, i->_iGetPrev);
  }

 //////////Set/////
  {
    bool bHead = (_pMap->_pHead->_iSetHead == _iHead);
    bool bTail = (_pMap->_pHead->_iSetTail == _iHead);

    if (!bHead) {
      if (bTail) {
        assert(i->_iSetNext == 0);
 // 
        _pMap->saveValue(&_pMap->_pHead->_iSetTail, i->_iSetPrev);
        _pMap->saveValue(&getBlockHead(i->_iSetPrev)->_iSetNext, (uint32_t)0);
      } else {
 //
        assert(i->_iSetNext != 0);
        _pMap->saveValue(&getBlockHead(i->_iSetPrev)->_iSetNext, i->_iSetNext);
        _pMap->saveValue(&getBlockHead(i->_iSetNext)->_iSetPrev, i->_iSetPrev);
      }
    } else {
      if (bTail) {
        assert(i->_iSetNext == 0);
        assert(i->_iSetPrev == 0);
 // 0
        _pMap->saveValue(&_pMap->_pHead->_iSetHead, (uint32_t)0);
        _pMap->saveValue(&_pMap->_pHead->_iSetTail, (uint32_t)0);
      } else {
 // 
 //
        assert(i->_iSetNext != 0);
        _pMap->saveValue(&_pMap->_pHead->_iSetHead, i->_iSetNext);
 // 0
        _pMap->saveValue(&getBlockHead(i->_iSetNext)->_iSetPrev, (uint32_t)0);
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
        assert(i->_iGetNext == 0);
 // 
        _pMap->saveValue(&_pMap->_pHead->_iGetTail, i->_iGetPrev);
        _pMap->saveValue(&getBlockHead(getBlockHead()->_iGetPrev)->_iGetNext,
                         (uint32_t)0);
      } else {
 //
        assert(getBlockHead()->_iGetNext != 0);
        _pMap->saveValue(&getBlockHead(i->_iGetPrev)->_iGetNext, i->_iGetNext);
        _pMap->saveValue(&getBlockHead(i->_iGetNext)->_iGetPrev, i->_iGetPrev);
      }
    } else {
      if (bTail) {
        assert(i->_iGetNext == 0);
        assert(i->_iGetPrev == 0);
 // 0
        _pMap->saveValue(&_pMap->_pHead->_iGetHead, (uint32_t)0);
        _pMap->saveValue(&_pMap->_pHead->_iGetTail, (uint32_t)0);
      } else {
 // 
 //
        assert(i->_iGetNext != 0);
        _pMap->saveValue(&_pMap->_pHead->_iGetHead, i->_iGetNext);
 // 0
        _pMap->saveValue(&getBlockHead(i->_iGetNext)->_iGetPrev, (uint32_t)0);
      }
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
  _pMap->saveValue(&i->_iSize, 0, false);
  _pMap->saveValue(&i->_iColor, RBTree::RED, false);
  _pMap->saveValue(&i->_iParent, 0, false);
  _pMap->saveValue(&i->_iLeftChild, 0, false);
  _pMap->saveValue(&i->_iRightChild, 0, false);
  _pMap->saveValue(&i->_iSetNext, 0, false);
  _pMap->saveValue(&i->_iSetPrev, 0, false);
  _pMap->saveValue(&i->_iGetNext, 0, false);
  _pMap->saveValue(&i->_iGetPrev, 0, false);
  _pMap->saveValue(&i->_iSyncTime, 0, false);
  _pMap->saveValue(&i->_bNextChunk, 0, false);
  _pMap->saveValue(&i->_iDataLen, 0, false);
  _pMap->saveValue(&i->_bDirty, 0, false);
  _pMap->saveValue(&i->_bOnlyKey, 0, false);

 // ,
 //
  _pMap->doUpdate();

 //
  deallocate();
}

void RBTree::Block::refreshSetList() {
  tagBlockHead *i = getBlockHead();

  assert(_pMap->_pHead->_iSetHead != 0);
  assert(_pMap->_pHead->_iSetTail != 0);

 //
  if (_pMap->_pHead->_iSyncTail == _iHead &&
      _pMap->_pHead->_iSetHead != _iHead) {
    _pMap->saveValue(&_pMap->_pHead->_iSyncTail, i->_iSetPrev);
  }

 // 
 //
  if (_pMap->_pHead->_iDirtyTail == _iHead &&
      _pMap->_pHead->_iSetHead != _iHead) {
 //
    _pMap->saveValue(&_pMap->_pHead->_iDirtyTail, i->_iSetPrev);
  } else if (_pMap->_pHead->_iDirtyTail == 0) {
 //
    _pMap->saveValue(&_pMap->_pHead->_iDirtyTail, _iHead);
  }

 // set
  if (_pMap->_pHead->_iSetHead == _iHead) {
 // Get
    refreshGetList();
    return;
  }

  uint32_t iPrev = i->_iSetPrev;
  uint32_t iNext = i->_iSetNext;

  assert(iPrev != 0);

 //
  _pMap->saveValue(&i->_iSetNext, _pMap->_pHead->_iSetHead);
  _pMap->saveValue(&getBlockHead(_pMap->_pHead->_iSetHead)->_iSetPrev, _iHead);
  _pMap->saveValue(&_pMap->_pHead->_iSetHead, _iHead);
  _pMap->saveValue(&i->_iSetPrev, (uint32_t)0);

 // Next
  _pMap->saveValue(&getBlockHead(iPrev)->_iSetNext, iNext);

 // Prev
  if (iNext != 0) {
    _pMap->saveValue(&getBlockHead(iNext)->_iSetPrev, iPrev);
  } else {
 //
    assert(_pMap->_pHead->_iSetTail == _iHead);
    _pMap->saveValue(&_pMap->_pHead->_iSetTail, iPrev);
  }

 // Get
  refreshGetList();
}

void RBTree::Block::refreshGetList() {
  assert(_pMap->_pHead->_iGetHead != 0);
  assert(_pMap->_pHead->_iGetTail != 0);

 //
  if (_pMap->_pHead->_iGetHead == _iHead) {
    return;
  }

  tagBlockHead *i = getBlockHead();

  uint32_t iPrev = i->_iGetPrev;
  uint32_t iNext = i->_iGetNext;

  assert(iPrev != 0);

 //
  if (_pMap->_pHead->_iBackupTail == _iHead) {
    _pMap->saveValue(&_pMap->_pHead->_iBackupTail, iPrev);
  }

 //
  _pMap->saveValue(&i->_iGetNext, _pMap->_pHead->_iGetHead);
  _pMap->saveValue(&getBlockHead(_pMap->_pHead->_iGetHead)->_iGetPrev, _iHead);
  _pMap->saveValue(&_pMap->_pHead->_iGetHead, _iHead);
  _pMap->saveValue(&i->_iGetPrev, (uint32_t)0);

 // Next
  _pMap->saveValue(&getBlockHead(iPrev)->_iGetNext, iNext);

 // Prev
  if (iNext != 0) {
    _pMap->saveValue(&getBlockHead(iNext)->_iGetPrev, iPrev);
  } else {
 //
    assert(_pMap->_pHead->_iGetTail == _iHead);
    _pMap->saveValue(&_pMap->_pHead->_iGetTail, iPrev);
  }
}

void RBTree::Block::deallocate(uint32_t iChunk) {
  tagChunkHead *pChunk = getChunkHead(iChunk);
  std::vector<uint32_t> v;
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

int RBTree::Block::allocate(uint32_t iDataLen,
                              std::vector<RBTree::BlockData> &vtData) {
  uint32_t fn = 0;

  tagBlockHead *i = getBlockHead();

 //
  fn = getBlockHead()->_iSize - sizeof(tagBlockHead);
  if (fn >= iDataLen) {
 // block,
 // chunk
    if (getBlockHead()->_bNextChunk) {
      uint32_t iNextChunk = i->_iNextChunk;
 //
      _pMap->saveValue(&i->_bNextChunk, false);
      _pMap->saveValue(&i->_iDataLen, (uint32_t)0);
 // ,
 // core
      deallocate(iNextChunk);
    }
    return RBTree::RT_OK;
  }

 //
  fn = iDataLen - fn;

  if (i->_bNextChunk) {
    tagChunkHead *pChunk = getChunkHead(i->_iNextChunk);

    while (true) {
      if (fn <= (pChunk->_iSize - sizeof(tagChunkHead))) {
 // chunk, chunk
        if (pChunk->_bNextChunk) {
          uint32_t iNextChunk = pChunk->_iNextChunk;
          _pMap->saveValue(&pChunk->_bNextChunk, false);
 // core, ,
          deallocate(iNextChunk);
        }
        return RBTree::RT_OK;
      }

 // 
      fn -= pChunk->_iSize - sizeof(tagChunkHead);

      if (pChunk->_bNextChunk) {
        pChunk = getChunkHead(pChunk->_iNextChunk);
      } else {
 // chunk, fn
        std::vector<uint32_t> chunks;
        int ret = allocateChunk(fn, chunks, vtData);
        if (ret != RBTree::RT_OK) {
 //
          return ret;
        }

        _pMap->saveValue(&pChunk->_bNextChunk, true);
        _pMap->saveValue(&pChunk->_iNextChunk, chunks[0]); // chunkchunk
        pChunk = getChunkHead(chunks[0]);
 // chunk, core,
 // chunk
        _pMap->saveValue(&pChunk->_bNextChunk, false);
        _pMap->saveValue(&pChunk->_iDataLen, (uint32_t)0);

 // chunk
        return joinChunk(pChunk, chunks);
      }
    }
  } else {
 // chunk, fn
    std::vector<uint32_t> chunks;
    int ret = allocateChunk(fn, chunks, vtData);
    if (ret != RBTree::RT_OK) {
 //
      return ret;
    }

    _pMap->saveValue(&i->_bNextChunk, true);
    _pMap->saveValue(&i->_iNextChunk, chunks[0]); // chunkchunk
    tagChunkHead *pChunk = getChunkHead(chunks[0]);
 // chunk, core,
 // chunk
    _pMap->saveValue(&pChunk->_bNextChunk, false);
    _pMap->saveValue(&pChunk->_iDataLen, (uint32_t)0);

 // chunk
    return joinChunk(pChunk, chunks);
  }

  return RBTree::RT_OK;
}

int RBTree::Block::joinChunk(tagChunkHead *pChunk,
                               const std::vector<uint32_t> chunks) {
  for (size_t i = 0; i < chunks.size(); ++i) {
    if (i == chunks.size() - 1) {
      _pMap->saveValue(&pChunk->_bNextChunk, false);
      return RBTree::RT_OK;
    } else {
      _pMap->saveValue(&pChunk->_bNextChunk, true);
      _pMap->saveValue(&pChunk->_iNextChunk, chunks[i + 1]);
      pChunk = getChunkHead(chunks[i + 1]);
      _pMap->saveValue(&pChunk->_bNextChunk, false);
      _pMap->saveValue(&pChunk->_iDataLen, (uint32_t)0);
    }
  }

  return RBTree::RT_OK;
}

int RBTree::Block::allocateChunk(uint32_t fn, std::vector<uint32_t> &chunks,
                                   std::vector<RBTree::BlockData> &vtData) {
  assert(fn > 0);

  while (true) {
    uint32_t iAllocSize = fn;
 //
    uint32_t t =
        _pMap->_pDataAllocator->allocateChunk(_iHead, iAllocSize, vtData);
    if (t == 0) {
 // 
      _pMap->_pDataAllocator->deallocateMemBlock(chunks);
      chunks.clear();
      return RBTree::RT_NO_MEMORY;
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

  return RBTree::RT_OK;
}

uint32_t RBTree::Block::getDataLen() {
  tagBlockHead *i = getBlockHead();

  uint32_t n = 0;
  if (!i->_bNextChunk) {
    n += i->_iDataLen;
    return n;
  }

 //
  n += i->_iSize - sizeof(tagBlockHead);
  tagChunkHead *pChunk = getChunkHead(i->_iNextChunk);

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
//
uint32_t RBTree::BlockAllocator::allocateMemBlock(
    uint32_t &iAllocSize, std::vector<RBTree::BlockData> &vtData) {
  size_t iIndex;
  size_t iTmp1 = (size_t)iAllocSize;
  _pChunkAllocator->allocate2(iTmp1, iTmp1, iIndex);
  iAllocSize = (uint32_t)iTmp1;

  if (iIndex == 0) {
    uint32_t ret = _pMap->eraseExcept(0, vtData);
    if (ret == 0)
 return 0; // goto begin;
  }

 // MemBlock,
  Block block(_pMap, (uint32_t)iIndex);
  block.makeNew(iAllocSize);

  _pMap->incChunkCount();

  return (uint32_t)iIndex;
}

uint32_t
RBTree::BlockAllocator::allocateChunk(uint32_t iAddr, uint32_t &iAllocSize,
                                        std::vector<RBTree::BlockData> &vtData) {
  size_t iIndex;
  size_t iTmp1 = (size_t)iAllocSize;
  _pChunkAllocator->allocate2(iTmp1, iTmp1, iIndex);
  iAllocSize = (uint32_t)iTmp1;

  if (iIndex == 0) {
    uint32_t ret = _pMap->eraseExcept(iAddr, vtData);
    if (ret == 0)
 return 0; // goto begin;
  }

  _pMap->incChunkCount();

  return (uint32_t)iIndex;
}

void RBTree::BlockAllocator::deallocateMemBlock(const std::vector<uint32_t> &v) {
  for (size_t i = 0; i < v.size(); i++) {
    _pChunkAllocator->deallocate2(v[i]);
    _pMap->delChunkCount();
  }
}

void RBTree::BlockAllocator::deallocateMemBlock(uint32_t v) {
  _pChunkAllocator->deallocate2(v);
  _pMap->delChunkCount();
}

///////////////////////////////////////////////////////////////////

RBTree::RBTreeLockItem::RBTreeLockItem(RBTree *pMap, uint32_t iAddr)
    : _pMap(pMap), _iAddr(iAddr) {}

RBTree::RBTreeLockItem::RBTreeLockItem(const RBTreeLockItem &mcmdi)
    : _pMap(mcmdi._pMap), _iAddr(mcmdi._iAddr) {}

RBTree::RBTreeLockItem &
RBTree::RBTreeLockItem::operator=(const RBTree::RBTreeLockItem &mcmdi) {
  if (this != &mcmdi) {
    _pMap = mcmdi._pMap;
    _iAddr = mcmdi._iAddr;
  }
  return (*this);
}

bool RBTree::RBTreeLockItem::operator==(
    const RBTree::RBTreeLockItem &mcmdi) {
  return _pMap == mcmdi._pMap && _iAddr == mcmdi._iAddr;
}

bool RBTree::RBTreeLockItem::operator!=(
    const RBTree::RBTreeLockItem &mcmdi) {
  return _pMap != mcmdi._pMap || _iAddr != mcmdi._iAddr;
}

bool RBTree::RBTreeLockItem::isDirty() {
  Block block(_pMap, _iAddr);
  return block.isDirty();
}

bool RBTree::RBTreeLockItem::isOnlyKey() {
  Block block(_pMap, _iAddr);
  return block.isOnlyKey();
}

time_t RBTree::RBTreeLockItem::getSyncTime() {
  Block block(_pMap, _iAddr);
  return block.getSyncTime();
}

int RBTree::RBTreeLockItem::get(std::string &k, std::string &v) {
  std::string s;

  Block block(_pMap, _iAddr);

  int ret = block.get(s);
  if (ret != RBTree::RT_OK) {
    return ret;
  }

  try {
    PackOut po(s.c_str(), s.length());
    po >> k;
    if (!block.isOnlyKey()) {
      po >> v;
    } else {
      v = "";
      return RBTree::RT_ONLY_KEY;
    }
  } catch (std::exception &ex) {
    assert(false);
    return RBTree::RT_EXCEPTION_ERR;
  }

  return RBTree::RT_OK;
}

int RBTree::RBTreeLockItem::get(std::string &k) {
  std::string s;

  Block block(_pMap, _iAddr);

  int ret = block.get(s);
  if (ret != RBTree::RT_OK) {
    return ret;
  }

  try {
    PackOut po(s.c_str(), s.length());
    po >> k;
  } catch (std::exception &ex) {
    assert(false);
    return RBTree::RT_EXCEPTION_ERR;
  }

  return RBTree::RT_OK;
}

int RBTree::RBTreeLockItem::set(const std::string &k, const std::string &v,
                                  bool bNewBlock,
                                  std::vector<RBTree::BlockData> &vtData) {
  Block block(_pMap, _iAddr);

  return block.set(k, v, bNewBlock, false, vtData);
}

int RBTree::RBTreeLockItem::set(const std::string &k, bool bNewBlock,
                                  std::vector<RBTree::BlockData> &vtData) {
  Block block(_pMap, _iAddr);

  return block.set(k, "", bNewBlock, true, vtData);
}

bool RBTree::RBTreeLockItem::equal(const std::string &k, std::string &k1, std::string &v,
                                     int &ret) {
  ret = get(k1, v);

  if ((ret == RBTree::RT_OK || ret == RBTree::RT_ONLY_KEY) && k == k1) {
    return true;
  }

  return false;
}

bool RBTree::RBTreeLockItem::equal(const std::string &k, std::string &k1, int &ret) {
  ret = get(k1);

  if (ret == RBTree::RT_OK && k == k1) {
    return true;
  }

  return false;
}

void RBTree::RBTreeLockItem::nextItem(int iType) {
  Block block(_pMap, _iAddr);

  if (iType == RBTreeLockIterator::IT_SET) {
    _iAddr = block.getBlockHead()->_iSetNext;
  } else if (iType == RBTreeLockIterator::IT_GET) {
    _iAddr = block.getBlockHead()->_iGetNext;
  } else if (iType == RBTreeLockIterator::IT_RBTREE) {
    if (block.hasRight()) {
 //
      block.moveToRight();
      while (block.hasLeft())
        block.moveToLeft();
    } else {
      while (
          block.hasParent() &&
          block.getHead() ==
              block.getBlockHead(block.getBlockHead()->_iParent)->_iRightChild)
        block.moveToParent();

      block.moveToParent();
    }
    _iAddr = block.getHead();
  }
}

void RBTree::RBTreeLockItem::prevItem(int iType) {
  Block block(_pMap, _iAddr);

  if (iType == RBTreeLockIterator::IT_SET) {
    _iAddr = block.getBlockHead()->_iSetPrev;
  } else if (iType == RBTreeLockIterator::IT_GET) {
    _iAddr = block.getBlockHead()->_iGetPrev;
  } else if (iType == RBTreeLockIterator::IT_RBTREE) {
    if (block.hasLeft()) {
 //
      block.moveToLeft();
      while (block.hasRight())
        block.moveToRight();
    } else {
      while (
          block.hasParent() &&
          block.getHead() ==
              block.getBlockHead(block.getBlockHead()->_iParent)->_iLeftChild)
        block.moveToParent();

      block.moveToParent();
    }
    _iAddr = block.getHead();
  }
}

///////////////////////////////////////////////////////////////////

RBTree::RBTreeLockIterator::RBTreeLockIterator()
    : _pMap(NULL), _iItem(NULL, 0), _iType(IT_RBTREE), _iOrder(IT_NEXT) {}

RBTree::RBTreeLockIterator::RBTreeLockIterator(RBTree *pMap, uint32_t iAddr,
                                                 int iType, int iOrder)
    : _pMap(pMap), _iItem(_pMap, iAddr), _iType(iType), _iOrder(iOrder) {}

RBTree::RBTreeLockIterator::RBTreeLockIterator(const RBTreeLockIterator &it)
    : _pMap(it._pMap), _iItem(it._iItem), _iType(it._iType),
      _iOrder(it._iOrder) {}

RBTree::RBTreeLockIterator &
RBTree::RBTreeLockIterator::operator=(const RBTreeLockIterator &it) {
  if (this != &it) {
    _pMap = it._pMap;
    _iItem = it._iItem;
    _iType = it._iType;
    _iOrder = it._iOrder;
  }

  return (*this);
}

bool RBTree::RBTreeLockIterator::operator==(const RBTreeLockIterator &mcmi) {
  if (_iItem.getAddr() != 0 || mcmi._iItem.getAddr() != 0) {
    return _iItem == mcmi._iItem && _iType == mcmi._iType &&
           _iOrder == mcmi._iOrder;
  }

  return true;
}

bool RBTree::RBTreeLockIterator::operator!=(const RBTreeLockIterator &mcmi) {
  if (_iItem.getAddr() != 0 || mcmi._iItem.getAddr() != 0) {
    return _iItem != mcmi._iItem || _iType != mcmi._iType ||
           _iOrder != mcmi._iOrder;
  }

  return false;
}

RBTree::RBTreeLockIterator &RBTree::RBTreeLockIterator::operator++() {
  if (_iOrder == IT_NEXT) {
    _iItem.nextItem(_iType);
  } else {
    _iItem.prevItem(_iType);
  }
  return (*this);
}

RBTree::RBTreeLockIterator RBTree::RBTreeLockIterator::operator++(int) {
  RBTreeLockIterator it(*this);

  if (_iOrder == IT_NEXT) {
    _iItem.nextItem(_iType);
  } else {
    _iItem.prevItem(_iType);
  }

  return it;
}

///////////////////////////////////////////////////////////////////

RBTree::RBTreeItem::RBTreeItem(RBTree *pMap, const std::string &key, bool bEnd)
    : _pMap(pMap), _key(key), _bEnd(bEnd) {}

RBTree::RBTreeItem::RBTreeItem(const RBTree::RBTreeItem &mcmdi)
    : _pMap(mcmdi._pMap), _key(mcmdi._key), _bEnd(mcmdi._bEnd) {}

RBTree::RBTreeItem &
RBTree::RBTreeItem::operator=(const RBTree::RBTreeItem &mcmdi) {
  if (this != &mcmdi) {
    _pMap = mcmdi._pMap;
    _key = mcmdi._key;
    _bEnd = mcmdi._bEnd;
  }
  return (*this);
}

bool RBTree::RBTreeItem::operator==(const RBTree::RBTreeItem &mcmdi) {
  if (_bEnd == mcmdi._bEnd) {
    return true;
  }
  return _pMap == mcmdi._pMap && _key == mcmdi._key;
}

bool RBTree::RBTreeItem::operator!=(const RBTree::RBTreeItem &mcmdi) {
  if (_bEnd == mcmdi._bEnd) {
    return false;
  }
  return _pMap != mcmdi._pMap || _key != mcmdi._key;
}

int RBTree::RBTreeItem::get(RBTree::BlockData &stData) {
  if (_bEnd) {
    return RBTree::RT_NO_DATA;
  }

  RBTree::lock_iterator it = _pMap->find(_key);
  if (it != _pMap->end()) {
    Block block(_pMap, it->getAddr());
    return block.getBlockData(stData);
  }

  return RBTree::RT_NO_DATA;
}

void RBTree::RBTreeItem::nextItem() {
  if (_bEnd) {
    return;
  }

  std::string k;
  int ret;
  RBTree::lock_iterator it = _pMap->upper_bound(_key);

  while (it != _pMap->end()) {
    ret = it->get(k);

    if (ret != RBTree::RT_OK && ret != RBTree::RT_ONLY_KEY) {
 //
      ++it;
      continue;
    }

    _key = k;
    _bEnd = false;
    return;
  }

  _bEnd = true;
}

void RBTree::RBTreeItem::prevItem() {
  if (_bEnd) {
    return;
  }

  std::string k;
  int ret;
  RBTree::lock_iterator it1 = _pMap->lower_bound(_key);
  RBTree::lock_iterator it(_pMap, it1->getAddr(),
                             RBTree::lock_iterator::IT_RBTREE,
                             RBTree::lock_iterator::IT_PREV);

  while (it != _pMap->end()) {
    ret = it->get(k);

    if (ret != RBTree::RT_OK && ret != RBTree::RT_ONLY_KEY) {
 //
      ++it;
      continue;
    }

 // key,
    if (k == _key) {
      ++it;
      continue;
    }

    _key = k;
    _bEnd = false;
    return;
  }

  _bEnd = true;
}

///////////////////////////////////////////////////////////////////

RBTree::RBTreeIterator::RBTreeIterator()
    : _pMap(NULL), _iItem(NULL, "", true), _iOrder(IT_NEXT) {}

RBTree::RBTreeIterator::RBTreeIterator(RBTree *pMap, const std::string &key,
                                         bool bEnd, int iOrder)
    : _pMap(pMap), _iItem(_pMap, key, bEnd), _iOrder(iOrder) {}

RBTree::RBTreeIterator::RBTreeIterator(const RBTreeIterator &it)
    : _pMap(it._pMap), _iItem(it._iItem), _iOrder(it._iOrder) {}

RBTree::RBTreeIterator &
RBTree::RBTreeIterator::operator=(const RBTreeIterator &it) {
  if (this != &it) {
    _pMap = it._pMap;
    _iItem = it._iItem;
    _iOrder = it._iOrder;
  }

  return (*this);
}

bool RBTree::RBTreeIterator::operator==(const RBTreeIterator &mcmi) {
  if (!_iItem.isEnd() || !mcmi._iItem.isEnd()) {
    return _iItem == mcmi._iItem && _iOrder == mcmi._iOrder;
  }

  return true;
}

bool RBTree::RBTreeIterator::operator!=(const RBTreeIterator &mcmi) {
  if (!_iItem.isEnd() || !mcmi._iItem.isEnd()) {
    return _iItem != mcmi._iItem || _iOrder != mcmi._iOrder;
  }

  return false;
}

RBTree::RBTreeIterator &RBTree::RBTreeIterator::operator++() {
  if (_iOrder == IT_NEXT) {
    _iItem.nextItem();
  } else {
    _iItem.prevItem();
  }
  return (*this);
}

RBTree::RBTreeIterator RBTree::RBTreeIterator::operator++(int) {
  RBTreeIterator it(*this);

  if (_iOrder == IT_NEXT) {
    _iItem.nextItem();
  } else {
    _iItem.prevItem();
  }

  return it;
}

///////////////////////////////////////////////////////////////////

void RBTree::init(void *pAddr) {
  _pHead = static_cast<tagMapHead *>(pAddr);
  _pstModifyHead = static_cast<tagModifyHead *>(
      (void *)((char *)pAddr + sizeof(tagMapHead)));
}

void RBTree::initDataBlockSize(uint32_t iMinDataSize, uint32_t iMaxDataSize,
                                 float fFactor) {
  _iMinDataSize = iMinDataSize;
  _iMaxDataSize = iMaxDataSize;
  _fFactor = fFactor;
}

void RBTree::create(void *pAddr, size_t iSize) {
  if (sizeof(tagMapHead) + sizeof(tagModifyHead) +
          sizeof(MemMultiChunkAllocator::tagChunkAllocatorHead) + 10 >
      iSize) {
    throw RBTreeException("[RBTree::create] mem size not enougth.");
  }

  if (_iMinDataSize == 0 || _iMaxDataSize == 0 || _fFactor < 1.0) {
    throw RBTreeException("[RBTree::create] init data size error:" +
                             Common::tostr(_iMinDataSize) + "|" +
                             Common::tostr(_iMaxDataSize) + "|" +
                             Common::tostr(_fFactor));
  }

  init(pAddr); // block size2
  if (sizeof(Block::tagBlockHead) + _pHead->_iMaxDataSize > (uint16_t)(-1)) {
    throw RBTreeException(
        "[RBTree::create] init block size error, block size must be less "
        "then " +
        Common::tostr((uint16_t)(-1) - sizeof(Block::tagBlockHead)));
  }

  _pHead->_cMaxVersion = MAX_VERSION;
  _pHead->_cMinVersion = MIN_VERSION;
  _pHead->_bReadOnly = false;
  _pHead->_bAutoErase = true;
  _pHead->_cEraseMode = ERASEBYGET;
  _pHead->_iMemSize = iSize;
  _pHead->_iMinDataSize = _iMinDataSize;
  _pHead->_iMaxDataSize = _iMaxDataSize;
  _pHead->_fFactor = _fFactor;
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
  _pHead->_iRootAddr = 0;

  void *pDataAddr = (char *)_pHead + sizeof(tagMapHead) + sizeof(tagModifyHead);

  _pDataAllocator->create(
      pDataAddr, iSize - ((char *)pDataAddr - (char *)_pHead),
      sizeof(Block::tagBlockHead) + _pHead->_iMinDataSize,
      sizeof(Block::tagBlockHead) + _pHead->_iMaxDataSize, _pHead->_fFactor);
}

void RBTree::connect(void *pAddr, size_t iSize) {
  init(pAddr);

  if (_pHead->_cMaxVersion != MAX_VERSION ||
      _pHead->_cMinVersion != MIN_VERSION) {
    std::ostringstream os;
    os << (int)_pHead->_cMaxVersion << "." << (int)_pHead->_cMinVersion
       << " != " << ((int)MAX_VERSION) << "." << ((int)MIN_VERSION);
    throw RBTreeException(
        "[RBTree::connect] rbtree map version not equal:" + os.str() +
        " (data != code)");
  }

  if (_pHead->_iMemSize != iSize) {
    throw RBTreeException("[RBTree::connect] rbtree map size not equal:" +
                             Common::tostr(_pHead->_iMemSize) +
                             "!=" + Common::tostr(iSize));
  }

  void *pDataAddr = (char *)_pHead + sizeof(tagMapHead) + sizeof(tagModifyHead);

  _pDataAllocator->connect(pDataAddr);

  _iMinDataSize = _pHead->_iMinDataSize;
  _iMaxDataSize = _pHead->_iMaxDataSize;
  _fFactor = _pHead->_fFactor;
}

int RBTree::append(void *pAddr, size_t iSize) {
  if (iSize <= _pHead->_iMemSize) {
    return -1;
  }

  init(pAddr);

  if (_pHead->_cMaxVersion != MAX_VERSION ||
      _pHead->_cMinVersion != MIN_VERSION) {
    std::ostringstream os;
    os << (int)_pHead->_cMaxVersion << "." << (int)_pHead->_cMinVersion
       << " != " << ((int)MAX_VERSION) << "." << ((int)MIN_VERSION);
    throw RBTreeException(
        "[RBTree::append] rbtree map version not equal:" + os.str() +
        " (data != code)");
  }

  _pHead->_iMemSize = iSize;

  void *pDataAddr = (char *)_pHead + sizeof(tagMapHead) + sizeof(tagModifyHead);

  _pDataAllocator->append(pDataAddr,
                          iSize - ((size_t)pDataAddr - (size_t)pAddr));

  _iMinDataSize = _pHead->_iMinDataSize;
  _iMaxDataSize = _pHead->_iMaxDataSize;
  _fFactor = _pHead->_fFactor;

  return 0;
}

void RBTree::clear() {
  FailureRecover check(this);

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
  _pHead->_iRootAddr = 0;

  _pDataAllocator->rebuild();
}

int RBTree::dump2file(const std::string &sFile) {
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

int RBTree::load5file(const std::string &sFile) {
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
    if (bEof) {
      break;
    }
  }
  fclose(fp);
  delete[] pBuffer;
  if (iLen == _pHead->_iMemSize) {
    return RT_OK;
  }

  return RT_LOAL_FILE_ERR;
}

int RBTree::checkDirty(const std::string &k) {
  FailureRecover check(this);

  incGetCount();

  int ret = RBTree::RT_OK;
  lock_iterator it = find(_pHead->_iRootAddr, k, ret);
  if (ret != RBTree::RT_OK) {
    return ret;
  }

 //
  if (it == end()) {
    return RBTree::RT_NO_DATA;
  }

 // Key
  if (it->isOnlyKey()) {
    return RBTree::RT_ONLY_KEY;
  }

  Block block(this, it->getAddr());
  if (block.isDirty()) {
    return RBTree::RT_DIRTY_DATA;
  }

  return RBTree::RT_OK;
}

int RBTree::setDirty(const std::string &k) {
  FailureRecover check(this);

  if (_pHead->_bReadOnly)
    return RT_READONLY;

  incGetCount();

  int ret = RBTree::RT_OK;
  lock_iterator it = find(_pHead->_iRootAddr, k, ret);
  if (ret != RBTree::RT_OK) {
    return ret;
  }

 // Key
  if (it == end()) {
    return RBTree::RT_NO_DATA;
  }

 // Key
  if (it->isOnlyKey()) {
    return RBTree::RT_ONLY_KEY;
  }

  Block block(this, it->getAddr());
  block.setDirty(true);
  block.refreshSetList();

  return RBTree::RT_OK;
}

int RBTree::setClean(const std::string &k) {
  FailureRecover check(this);

  if (_pHead->_bReadOnly)
    return RT_READONLY;

  incGetCount();

  int ret = RBTree::RT_OK;
  lock_iterator it = find(_pHead->_iRootAddr, k, ret);
  if (ret != RBTree::RT_OK) {
    return ret;
  }

 // Key
  if (it == end()) {
    return RBTree::RT_NO_DATA;
  }

 // Key
  if (it->isOnlyKey()) {
    return RBTree::RT_ONLY_KEY;
  }

  Block block(this, it->getAddr());
  block.setDirty(false);
  block.refreshSetList();

  return RBTree::RT_OK;
}

int RBTree::get(const std::string &k, std::string &v, time_t &iSyncTime) {
  FailureRecover check(this);

  incGetCount();

  int ret = RBTree::RT_OK;

  lock_iterator it = find(_pHead->_iRootAddr, k, v, ret);

  if (ret != RBTree::RT_OK && ret != RBTree::RT_ONLY_KEY) {
    return ret;
  }

 //
  if (it == end()) {
    return RBTree::RT_NO_DATA;
  }

 // Key
  if (it->isOnlyKey()) {
    return RBTree::RT_ONLY_KEY;
  }

  Block block(this, it->getAddr());
  iSyncTime = block.getSyncTime();

 // get
  if (!_pHead->_bReadOnly) {
    block.refreshGetList();
  }

  return RBTree::RT_OK;
}

int RBTree::get(const std::string &k, std::string &v) {
  time_t iSyncTime;
  return get(k, v, iSyncTime);
}

int RBTree::set(const std::string &k, const std::string &v, bool bDirty,
                  std::vector<BlockData> &vtData) {
  FailureRecover check(this);
  incGetCount();

  if (_pHead->_bReadOnly)
    return RT_READONLY;

  int ret = RBTree::RT_OK;
  lock_iterator it = find(_pHead->_iRootAddr, k, ret);
  bool bNewBlock = false;

  if (ret != RBTree::RT_OK) {
    return ret;
  }

  if (it == end()) {
    PackIn pi;
    pi << k;
    pi << v;
    uint32_t iAllocSize = sizeof(Block::tagBlockHead) + pi.length();

 // 
    uint32_t iAddr = _pDataAllocator->allocateMemBlock(iAllocSize, vtData);
    if (iAddr == 0) {
      return RBTree::RT_NO_MEMORY;
    }

    it = RBTreeLockIterator(this, iAddr, RBTreeLockIterator::IT_GET,
                            RBTreeLockIterator::IT_NEXT);

    bNewBlock = true;
  }

  ret = it->set(k, v, bNewBlock, vtData);
  if (ret != RBTree::RT_OK) {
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

  return RBTree::RT_OK;
}

int RBTree::set(const std::string &k, std::vector<BlockData> &vtData) {
  FailureRecover check(this);

  incGetCount();

  if (_pHead->_bReadOnly)
    return RT_READONLY;

  int ret = RBTree::RT_OK;
  lock_iterator it = find(_pHead->_iRootAddr, k, ret);
  bool bNewBlock = false;

  if (ret != RBTree::RT_OK) {
    return ret;
  }

  if (it == end()) {
    PackIn pi;
    pi << k;
    uint32_t iAllocSize = sizeof(Block::tagBlockHead) + pi.length();

 // 
    uint32_t iAddr = _pDataAllocator->allocateMemBlock(iAllocSize, vtData);
    if (iAddr == 0) {
      return RBTree::RT_NO_MEMORY;
    }

    it = RBTreeLockIterator(this, iAddr, RBTreeLockIterator::IT_GET,
                            RBTreeLockIterator::IT_NEXT);

    bNewBlock = true;
  }

  ret = it->set(k, bNewBlock, vtData);
  if (ret != RBTree::RT_OK) {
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
  return RBTree::RT_OK;
}

int RBTree::del(const std::string &k, BlockData &data) {
  FailureRecover check(this);

  incGetCount();

  if (_pHead->_bReadOnly)
    return RT_READONLY;

  int ret = RBTree::RT_OK;

  data._key = k;

  lock_iterator it = find(_pHead->_iRootAddr, k, data._value, ret);
  if (ret != RBTree::RT_OK && ret != RBTree::RT_ONLY_KEY) {
    return ret;
  }

  if (it == end()) {
    return RBTree::RT_NO_DATA;
  }

  Block block(this, it->getAddr());
  ret = block.getBlockData(data);
  block.erase();

  return ret;
}

int RBTree::erase(int radio, BlockData &data, bool bCheckDirty) {
  FailureRecover check(this);

  if (_pHead->_bReadOnly)
    return RT_READONLY;

  if (radio <= 0)
    radio = 1;
  if (radio >= 100)
    radio = 100;

  uint32_t iAddr = _pHead->_iGetTail;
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
      }
      return RT_OK;
    }
  }
  int ret = block.getBlockData(data);
  block.erase();
  if (ret == RBTree::RT_OK) {
    return RBTree::RT_ERASE_OK;
  }

  return ret;
}

void RBTree::sync() {
  FailureRecover check(this);

  _pHead->_iSyncTail = _pHead->_iDirtyTail;
}

int RBTree::sync(time_t iNowTime, BlockData &data) {
  FailureRecover check(this);

  uint32_t iAddr = _pHead->_iSyncTail;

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
  if (ret != RBTree::RT_OK) {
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

void RBTree::backup(bool bForceFromBegin) {
  FailureRecover check(this);
  if (bForceFromBegin || _pHead->_iBackupTail == 0) {
 // Get,
 //
    _pHead->_iBackupTail = _pHead->_iGetTail;
  }
}

int RBTree::backup(BlockData &data) {
  FailureRecover check(this);

  uint32_t iAddr = _pHead->_iBackupTail;

 // RT_OK
  if (iAddr == 0) {
    return RT_OK;
  }

  Block block(this, iAddr);
  int ret = block.getBlockData(data);

 //
  _pHead->_iBackupTail = block.getBlockHead()->_iGetPrev;

  if (ret == RBTree::RT_OK) {
    return RBTree::RT_NEED_BACKUP;
  }
  return ret;
}

/////////////////////////////////////////////////////////////////////////////////////

RBTree::nolock_iterator RBTree::nolock_begin() {
  FailureRecover check(this);

  if (_pHead->_iRootAddr == 0) {
    return nolock_end();
  }

  Block root(this, _pHead->_iRootAddr);
 //
  while (root.hasLeft()) {
    root.moveToLeft();
  }

  std::string key;
  lock_iterator it(this, root.getHead(), lock_iterator::IT_RBTREE,
                   lock_iterator::IT_NEXT);

  while (true) {
    RBTreeLockItem item(this, it->getAddr());

    int ret = item.get(key);
    if (ret != RBTree::RT_OK && ret != RBTree::RT_ONLY_KEY) {
 // 
      ++it;
      continue;
    } else {
      break;
    }
  }

  return nolock_iterator(this, key, false, lock_iterator::IT_NEXT);
}

RBTree::nolock_iterator RBTree::nolock_rbegin() {
  FailureRecover check(this);

  if (_pHead->_iRootAddr == 0) {
    return nolock_end();
  }

  Block root(this, _pHead->_iRootAddr);
 //
  while (root.hasRight()) {
    root.moveToRight();
  }

  std::string key;
  lock_iterator it(this, root.getHead(), lock_iterator::IT_RBTREE,
                   lock_iterator::IT_PREV);

  while (true) {
    RBTreeLockItem item(this, it->getAddr());

    int ret = item.get(key);
    if (ret != RBTree::RT_OK && ret != RBTree::RT_ONLY_KEY) {
      ++it;
      continue;
    } else {
      break;
    }
  }

  return nolock_iterator(this, key, false, lock_iterator::IT_PREV);
}

////////////////////////////////////////////////////////////////////////////////
///

RBTree::lock_iterator RBTree::begin() {
  FailureRecover check(this);

  if (_pHead->_iRootAddr == 0) {
    return end();
  }

  Block root(this, _pHead->_iRootAddr);
 //

  while (root.hasLeft()) {
    root.moveToLeft();
  }

  return lock_iterator(this, root.getHead(), lock_iterator::IT_RBTREE,
                       lock_iterator::IT_NEXT);
}

RBTree::lock_iterator RBTree::rbegin() {
  FailureRecover check(this);

  if (_pHead->_iRootAddr == 0) {
    return end();
  }

  Block root(this, _pHead->_iRootAddr);
 //

  while (root.hasRight()) {
    root.moveToRight();
  }

  return lock_iterator(this, root.getHead(), lock_iterator::IT_RBTREE,
                       lock_iterator::IT_PREV);
}

RBTree::lock_iterator RBTree::find(const std::string &k) {
  FailureRecover check(this);
  int ret;
  return find(_pHead->_iRootAddr, k, ret);
}

RBTree::lock_iterator RBTree::rfind(const std::string &k) {
  FailureRecover check(this);
  int ret;
  return find(_pHead->_iRootAddr, k, ret, false);
}

RBTree::lock_iterator RBTree::lower_bound(const std::string &k) {
  FailureRecover check(this);

  if (_pHead->_iRootAddr == 0) {
    return end();
  }

  Block last = getLastBlock(k);
  RBTreeLockItem item(this, last.getHead());
  std::string k1;
  item.get(k1); // k map
  if (_lessf(k1, k)) {
    lock_iterator it(this, last.getHead(), lock_iterator::IT_RBTREE,
                     lock_iterator::IT_NEXT);
    ++it;
    return it;
  }
  return lock_iterator(this, last.getHead(), lock_iterator::IT_RBTREE,
                       lock_iterator::IT_NEXT);
}

RBTree::lock_iterator RBTree::upper_bound(const std::string &k) {
  FailureRecover check(this);

  if (_pHead->_iRootAddr == 0) {
    return end();
  }

  Block last = getLastBlock(k);
  RBTreeLockItem item(this, last.getHead());
  std::string k1;
  item.get(k1); // k < map
  if (_lessf(k, k1)) {
    lock_iterator it(this, last.getHead(), lock_iterator::IT_RBTREE,
                     lock_iterator::IT_NEXT);
    return it;
  } // k >= map
  lock_iterator it(this, last.getHead(), lock_iterator::IT_RBTREE,
                   lock_iterator::IT_NEXT);
  ++it;
  return it;
}

pair<RBTree::lock_iterator, RBTree::lock_iterator>
RBTree::equal_range(const std::string &k1, const std::string &k2) {
  FailureRecover check(this);

  pair<lock_iterator, lock_iterator> pit;

  if (_lessf(k2, k1)) {
    pit.first = end();
    pit.second = end();
    return pit;
  }
  pit.first = lower_bound(k1);
  pit.second = upper_bound(k2);

  return pit;
}

///////////////////////////////////////////////////////////////////////////////////////////
///
RBTree::lock_iterator RBTree::beginSetTime() {
  FailureRecover check(this);
  return lock_iterator(this, _pHead->_iSetHead, lock_iterator::IT_SET,
                       lock_iterator::IT_NEXT);
}

RBTree::lock_iterator RBTree::rbeginSetTime() {
  FailureRecover check(this);
  return lock_iterator(this, _pHead->_iSetTail, lock_iterator::IT_SET,
                       lock_iterator::IT_PREV);
}

RBTree::lock_iterator RBTree::beginGetTime() {
  FailureRecover check(this);
  return lock_iterator(this, _pHead->_iGetHead, lock_iterator::IT_GET,
                       lock_iterator::IT_NEXT);
}

RBTree::lock_iterator RBTree::rbeginGetTime() {
  FailureRecover check(this);
  return lock_iterator(this, _pHead->_iGetTail, lock_iterator::IT_GET,
                       lock_iterator::IT_PREV);
}

RBTree::lock_iterator RBTree::beginDirty() {
  FailureRecover check(this);
  return lock_iterator(this, _pHead->_iDirtyTail, lock_iterator::IT_SET,
                       lock_iterator::IT_PREV);
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////

std::string RBTree::desc() {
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
    s << "[ElementCount     = " << _pHead->_iElementCount << "]" << std::endl;
    s << "[EraseCount       = " << _pHead->_iEraseCount << "]" << std::endl;
    s << "[RootAddr         = " << _pHead->_iRootAddr << "]" << std::endl;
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

uint32_t RBTree::eraseExcept(uint32_t iNowAddr, std::vector<BlockData> &vtData) {
 //
  doUpdate();

 //
  if (!_pHead->_bAutoErase)
    return 0;

  uint32_t n = _pHead->_iEraseCount;
  if (n == 0)
    n = 10;
  uint32_t d = n;

  while (d != 0) {
    uint32_t iAddr;

 //
    if (_pHead->_cEraseMode == RBTree::ERASEBYSET) {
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
      if (_pHead->_cEraseMode == RBTree::ERASEBYSET) {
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
    if (ret == RBTree::RT_OK) {
      vtData.push_back(data);
      d--;
    } else if (ret == RBTree::RT_NO_DATA) {
      d--;
    }

 //
    FailureRecover check(this);
 //
    block1.erase();
  }

  return n - d;
}

RBTree::Block RBTree::getLastBlock(const std::string &k) {
  assert(_pHead->_iRootAddr != 0);

  uint32_t iNowAddr = _pHead->_iRootAddr;

  Block block(this, iNowAddr);

  while (iNowAddr != 0) {
    BlockData data;

    int iRet = block.getBlockData(data);
    if (iRet != RBTree::RT_OK && iRet != RBTree::RT_ONLY_KEY) {
      block.erase();
 // ,
      iNowAddr = _pHead->_iRootAddr;
      continue;
    }

    iNowAddr = block.getHead();

    if (_lessf(k, data._key)) {
      if (!block.moveToLeft())
        break;
    } else if (_lessf(data._key, k)) {
      if (!block.moveToRight())
        break;
    } else {
      break;
    }
  }

  return Block(this, iNowAddr);
}

RBTree::lock_iterator RBTree::find(uint32_t iAddr, const std::string &k,
                                       int &ret, bool bOrder) {
  if (iAddr == 0)
    return end();

  ret = RBTree::RT_OK;

  std::string k1;
  Block block(this, iAddr);

  RBTreeLockItem mcmdi(this, block.getHead());
  if (mcmdi.equal(k, k1, ret)) {
    incHitCount();
    if (bOrder) {
      return lock_iterator(this, block.getHead(), lock_iterator::IT_RBTREE,
                           lock_iterator::IT_NEXT);
    } else {
      return lock_iterator(this, block.getHead(), lock_iterator::IT_RBTREE,
                           lock_iterator::IT_PREV);
    }
  }

  if (_lessf(k, k1)) {
    if (block.moveToLeft()) {
      return find(block.getHead(), k, ret);
    }
  } else {
    if (block.moveToRight()) {
      return find(block.getHead(), k, ret);
    }
  }

  return end();
}

RBTree::lock_iterator RBTree::find(uint32_t iAddr, const std::string &k,
                                       std::string &v, int &ret) {
  if (iAddr == 0)
    return end();

  ret = RBTree::RT_OK;

  std::string k1;
  Block block(this, iAddr);

  RBTreeLockItem mcmdi(this, block.getHead());
  if (mcmdi.equal(k, k1, v, ret)) {
    incHitCount();
    return lock_iterator(this, block.getHead(), lock_iterator::IT_RBTREE,
                         lock_iterator::IT_NEXT);
  }

  if (_lessf(k, k1)) {
    if (block.moveToLeft()) {
      return find(block.getHead(), k, v, ret);
    }
  } else {
    if (block.moveToRight()) {
      return find(block.getHead(), k, v, ret);
    }
  }

  return end();
}

void RBTree::doRecover() {
 // ==1 copy, ,
  if (_pstModifyHead->_cModifyStatus == 1) {
    for (int i = _pstModifyHead->_iNowIndex - 1; i >= 0; i--) {
      if (_pstModifyHead->_stModifyData[i]._cBytes == sizeof(uint64_t)) {
        *(uint64_t *)((char *)_pHead +
                      _pstModifyHead->_stModifyData[i]._iModifyAddr) =
            _pstModifyHead->_stModifyData[i]._iModifyValue;
      }
      //#if __WORDSIZE == 64
      else if (_pstModifyHead->_stModifyData[i]._cBytes == sizeof(uint32_t)) {
        *(uint32_t *)((char *)_pHead +
                      _pstModifyHead->_stModifyData[i]._iModifyAddr) =
            (uint32_t)_pstModifyHead->_stModifyData[i]._iModifyValue;
      }
      //#endif
      else if (_pstModifyHead->_stModifyData[i]._cBytes == sizeof(uint16_t)) {
        *(uint16_t *)((char *)_pHead +
                      _pstModifyHead->_stModifyData[i]._iModifyAddr) =
            (uint16_t)_pstModifyHead->_stModifyData[i]._iModifyValue;
      } else if (_pstModifyHead->_stModifyData[i]._cBytes == sizeof(uint8_t)) {
        *(uint8_t *)((char *)_pHead +
                     _pstModifyHead->_stModifyData[i]._iModifyAddr) =
            (bool)_pstModifyHead->_stModifyData[i]._iModifyValue;
      } else {
        assert(true);
      }
    }
    _pstModifyHead->_iNowIndex = 0;
    _pstModifyHead->_cModifyStatus = 0;
  }
}

void RBTree::doUpdate() {
 // ==2,,
  if (_pstModifyHead->_cModifyStatus == 1) {
    _pstModifyHead->_iNowIndex = 0;
    _pstModifyHead->_cModifyStatus = 0;
  }
}

} // namespace tinylib
