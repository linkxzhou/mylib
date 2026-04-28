#include "tinylib_mem_chunk.h"
#include <cassert>
#include <algorithm>
#include <sstream>
#include <iostream>
#include <string.h>

namespace tinylib
{

MemChunk::MemChunk()
: _pHead(NULL)
, _pData(NULL)
{
}

size_t MemChunk::calcMemSize(size_t iBlockSize, size_t iBlockCount)
{
    return iBlockSize * iBlockCount + sizeof(tagChunkHead);
}

size_t MemChunk::calcBlockCount(size_t iMemSize, size_t iBlockSize)
{
    if(iMemSize <= sizeof(tagChunkHead))
    {
        return 0;
    }

    return std::min(((iMemSize - sizeof(tagChunkHead)) / iBlockSize), (size_t)(-1));
}

void MemChunk::create(void *pAddr, size_t iBlockSize, size_t iBlockCount)
{
    assert(iBlockSize > sizeof(size_t));

    init(pAddr);

    _pHead->_iBlockSize             = iBlockSize;
    _pHead->_iBlockCount            = iBlockCount;
    _pHead->_firstAvailableBlock    = 0;
    _pHead->_blockAvailable         = iBlockCount;

    memset(_pData, 0x00, iBlockCount*iBlockSize);

    unsigned char *pt               = _pData;
    for(size_t i = 0; i != iBlockCount; pt+= iBlockSize)
    {
        ++i;
        memcpy(pt, &i, sizeof(size_t)); //ÿ���һ���ֽ�ֱ��ָ����һ�����õ�block���, ���һ������
    }
}

void MemChunk::connect(void *pAddr)
{
    init(pAddr);
}

void MemChunk::init(void *pAddr)
{
    _pHead = static_cast<tagChunkHead*>(pAddr);
    _pData = (unsigned char*)((char*)_pHead + sizeof(tagChunkHead));
}

void* MemChunk::allocate()
{
    if(!isBlockAvailable()) return NULL;

    unsigned char *result        = _pData + (_pHead->_firstAvailableBlock * _pHead->_iBlockSize);

    --_pHead->_blockAvailable;

    _pHead->_firstAvailableBlock = *((size_t *)result);

    memset(result, 0x00, sizeof(_pHead->_iBlockSize));

    return result;
}

void* MemChunk::allocate2(size_t &iIndex)
{
	iIndex = _pHead->_firstAvailableBlock + 1;

    void *pAddr = allocate();

	if(pAddr == NULL)
	{
        iIndex = 0;
		return NULL;
	}

	return pAddr;
}

void MemChunk::deallocate(void *pAddr)
{
    assert(pAddr >= _pData);

    unsigned char* prelease = static_cast<unsigned char*>(pAddr);

    assert((prelease - _pData) % _pHead->_iBlockSize == 0);

    memset(pAddr, 0x00, _pHead->_iBlockSize);

    *((size_t *)prelease) = _pHead->_firstAvailableBlock;

    _pHead->_firstAvailableBlock = static_cast<size_t>((prelease - _pData)/_pHead->_iBlockSize);

    assert(_pHead->_firstAvailableBlock == (prelease - _pData)/_pHead->_iBlockSize);

    ++_pHead->_blockAvailable;
}

void MemChunk::deallocate2(size_t iIndex)
{
    assert(iIndex > 0 && iIndex <= _pHead->_iBlockCount);

    void *pAddr = _pData + (iIndex - 1) * _pHead->_iBlockSize;

	deallocate(pAddr);
}

void* MemChunk::getAbsolute(size_t iIndex)
{
	assert(iIndex > 0 && iIndex <= _pHead->_iBlockCount);

	void* pAddr = _pData + (iIndex - 1) * _pHead->_iBlockSize;

	return pAddr;
}

size_t MemChunk::getRelative(void *pAddr)
{
    assert((char*)pAddr >= (char*)_pData && ((char*)pAddr <= (char*)_pData + _pHead->_iBlockSize * _pHead->_iBlockCount));
    assert(((char*)pAddr - (char*)_pData) % _pHead->_iBlockSize == 0);

    return 1 + ((char*)pAddr - (char*)_pData) / _pHead->_iBlockSize;
}

void MemChunk::rebuild()
{
    assert(_pHead);

    _pHead->_firstAvailableBlock    = 0;
    _pHead->_blockAvailable         = _pHead->_iBlockCount;

    memset(_pData, 0x00, _pHead->_iBlockCount*_pHead->_iBlockSize);

    unsigned char *pt               = _pData;
    for(size_t i = 0; i != _pHead->_iBlockCount; pt+= _pHead->_iBlockSize)
    {
        ++i;
        memcpy(pt, &i, sizeof(size_t)); //ÿ���һ��ֱ��ָ����һ�����õ�block���, ���һ������
    }
}

MemChunk::tagChunkHead MemChunk::getChunkHead() const
{
    return *_pHead;
}

////////////////////////////////////////////////////////////////////
//

MemChunkAllocator::MemChunkAllocator()
: _pHead(NULL),_pChunk(NULL)
{
}

void MemChunkAllocator::init(void *pAddr)
{
    _pHead  = static_cast<tagChunkAllocatorHead*>(pAddr);
    _pChunk = (char*)_pHead + sizeof(tagChunkAllocatorHead);
}

void MemChunkAllocator::initChunk()
{
    assert(_pHead->_iSize > sizeof(tagChunkAllocatorHead));

    size_t iChunkCapacity = _pHead->_iSize - sizeof(tagChunkAllocatorHead);

    assert(iChunkCapacity > MemChunk::getHeadSize());

    size_t  iBlockCount   = (iChunkCapacity - MemChunk::getHeadSize()) / _pHead->_iBlockSize;

    assert(iBlockCount > 0);

    _chunk.create((void*)((char *)_pChunk), _pHead->_iBlockSize, iBlockCount);
}

void MemChunkAllocator::create(void *pAddr, size_t iSize, size_t iBlockSize)
{
    init(pAddr);

    _pHead->_iSize       = iSize;
    _pHead->_iBlockSize  = iBlockSize;

    initChunk();
}

void MemChunkAllocator::connectChunk()
{
    assert(_pHead->_iSize > sizeof(tagChunkAllocatorHead));

    size_t iChunkCapacity = _pHead->_iSize - sizeof(tagChunkAllocatorHead);

    assert(iChunkCapacity > MemChunk::getHeadSize());

    _chunk.connect((void*)((char *)_pChunk));
}

void MemChunkAllocator::connect(void *pAddr)
{
    init(pAddr);

    connectChunk();
}

void MemChunkAllocator::rebuild()
{
    _chunk.rebuild();
}

void* MemChunkAllocator::allocate()
{
    return _chunk.allocate();
}

void* MemChunkAllocator::allocate2(size_t &iIndex)
{
	return _chunk.allocate2(iIndex);
}

void MemChunkAllocator::deallocate(void *pAddr)
{
    assert(pAddr >= _pChunk);

    _chunk.deallocate(pAddr);
}

void MemChunkAllocator::deallocate2(size_t iIndex)
{
	_chunk.deallocate2(iIndex);
}

MemChunk::tagChunkHead MemChunkAllocator::getBlockDetail() const
{
    return _chunk.getChunkHead();
}

/////////////////////////////////////////////////////////////////////////////////////////////////
//
MemMultiChunkAllocator::MemMultiChunkAllocator()
: _pHead(NULL), _pChunk(NULL),_iBlockCount(0),_iAllIndex(0), _nallocator(NULL)
{
}

MemMultiChunkAllocator::~MemMultiChunkAllocator()
{
    clear();
}

void MemMultiChunkAllocator::clear()
{
    for(size_t i = 0; i < _allocator.size(); i++)
    {
        delete _allocator[i];
    }
    _allocator.clear();

    if(_nallocator)
    {
        _nallocator->clear();
        delete _nallocator;
        _nallocator = NULL;
    }

    _vBlockSize.clear();

    _pHead = NULL;
    _pChunk = NULL;
    _iBlockCount = 0;
	_iAllIndex = 0;
}

std::vector<size_t> MemMultiChunkAllocator::getBlockSize()  const
{
    std::vector<size_t> v = _vBlockSize;
    if(_nallocator)
    {
		std::vector<size_t> vNext = _nallocator->getBlockSize();
        copy(vNext.begin(), vNext.end(), inserter(v, v.end()));
    }

    return v;
}

size_t MemMultiChunkAllocator::getCapacity() const
{
    size_t iCapacity = 0;
    for(size_t i = 0; i < _allocator.size(); i++)
    {
        iCapacity += _allocator[i]->getCapacity();
    }

    if(_nallocator)
    {
        iCapacity += _nallocator->getCapacity();
    }

    return iCapacity;
}

std::vector<MemChunk::tagChunkHead> MemMultiChunkAllocator::getBlockDetail() const
{
    std::vector<MemChunk::tagChunkHead> vt;
    for(size_t i = 0; i < _allocator.size(); i++)
    {
        vt.push_back(_allocator[i]->getBlockDetail());
    }

    if(_nallocator)
    {
        std::vector<MemChunk::tagChunkHead> v = _nallocator->getBlockDetail();

        copy(v.begin(), v.end(), inserter(vt, vt.end()));
    }

    return vt;
}

std::vector<size_t> MemMultiChunkAllocator::singleBlockChunkCount() const
{
    std::vector<size_t> vv;
    vv.push_back(_iBlockCount);

    if(_nallocator)
    {
        std::vector<size_t> v = _nallocator->singleBlockChunkCount();
        copy(v.begin(), v.end(), inserter(vv, vv.end()));
    }

    return vv;
}

size_t MemMultiChunkAllocator::allBlockChunkCount() const
{
    size_t n = _iBlockCount * _vBlockSize.size();

    if(_nallocator)
    {
        n += _nallocator->allBlockChunkCount();
    }

    return n;
}

void MemMultiChunkAllocator::init(void *pAddr)
{
    _pHead  = static_cast<tagChunkAllocatorHead*>(pAddr);
    _pChunk = (char*)_pHead + sizeof(tagChunkAllocatorHead);
}

void MemMultiChunkAllocator::calc()
{
    _vBlockSize.clear();

    //ÿ��block��С�ܺ�
    size_t sum = 0;
    for(size_t n = _pHead->_iMinBlockSize; n < _pHead->_iMaxBlockSize; )
    {
        sum += n;
        _vBlockSize.push_back(n);

        if(_pHead->_iMaxBlockSize > _pHead->_iMinBlockSize)
        {
            n = std::max((size_t)(n*_pHead->_fFactor), n+1);    //�����ڴ���СҪ+1
        }
    }

    sum += _pHead->_iMaxBlockSize;
    _vBlockSize.push_back(_pHead->_iMaxBlockSize);

    assert(_pHead->_iSize > (MemMultiChunkAllocator::getHeadSize() + MemChunkAllocator::getHeadSize()*_vBlockSize.size() + MemChunk::getHeadSize()*_vBlockSize.size()));

    //�����ĸ���
    _iBlockCount = (_pHead->_iSize
                    - MemMultiChunkAllocator::getHeadSize()
                    - MemChunkAllocator::getHeadSize() * _vBlockSize.size()
                    - MemChunk::getHeadSize() * _vBlockSize.size())/sum;

    assert(_iBlockCount >= 1);
}

void MemMultiChunkAllocator::create(void *pAddr, size_t iSize, size_t iMinBlockSize, size_t iMaxBlockSize, float fFactor)
{
    assert(iMaxBlockSize >= iMinBlockSize);
    assert(fFactor >= 1.0);

    init(pAddr);

    _pHead->_iSize          = iSize;
    _pHead->_iTotalSize     = iSize;
    _pHead->_iMinBlockSize  = iMinBlockSize;
    _pHead->_iMaxBlockSize  = iMaxBlockSize;
    _pHead->_fFactor        = fFactor;
    _pHead->_iNext          = 0;

    calc();

    //��ʼ��ÿ�ֿ�ķ�����
    char *pChunkBegin = (char*)_pChunk;
    for(size_t i = 0; i < _vBlockSize.size(); i++)
    {
        MemChunkAllocator *p = new MemChunkAllocator;
        size_t iAllocSize = MemChunkAllocator::getHeadSize() + MemChunk::calcMemSize(_vBlockSize[i], _iBlockCount);
        p->create(pChunkBegin, iAllocSize, _vBlockSize[i]);
        pChunkBegin += iAllocSize;
        _allocator.push_back(p);
    }

    _iAllIndex = _allocator.size() * getBlockCount();
}

void MemMultiChunkAllocator::connect(void *pAddr)
{
    clear();

    init(pAddr);

    calc();

    //��ʼ��ÿ�ֿ�ķ�����
    char *pChunkBegin = (char*)_pChunk;
    for(size_t i = 0; i < _vBlockSize.size(); i++)
    {
        MemChunkAllocator *p = new MemChunkAllocator;

        p->connect(pChunkBegin);
        pChunkBegin += MemChunkAllocator::getHeadSize() + MemChunk::calcMemSize(_vBlockSize[i], _iBlockCount);
        _allocator.push_back(p);
    }

    _iAllIndex = _allocator.size() * getBlockCount();

    //û�к����Ŀռ���
    if(_pHead->_iNext == 0)
    {
        return;
    }

    assert(_pHead->_iNext == _pHead->_iSize);
    assert(_nallocator == NULL);

    //��һ���ַ, ע��������Ƕ�׵�, ��չ����ռ��ʱ��ע��
    tagChunkAllocatorHead   *pNextHead = (tagChunkAllocatorHead   *)((char*)_pHead + _pHead->_iNext);
    _nallocator = new MemMultiChunkAllocator();
    _nallocator->connect(pNextHead);
}

void MemMultiChunkAllocator::rebuild()
{
    for(size_t i = 0; i < _allocator.size(); i++)
    {
        _allocator[i]->rebuild();
    }

    if(_nallocator)
    {
        _nallocator->rebuild();
    }
}

MemMultiChunkAllocator *MemMultiChunkAllocator::lastAlloc()
{
    if(_nallocator == NULL)
        return NULL;

    MemMultiChunkAllocator *p = _nallocator;

    while(p && p->_nallocator)
    {
        p = p->_nallocator;
    }

    return p;
}

void MemMultiChunkAllocator::append(void *pAddr, size_t iSize)
{
    connect(pAddr);

    //��չ��Ŀռ��ַһ����Ҫ>��ʼ�Ŀռ�
    assert(iSize > _pHead->_iTotalSize);

    //��չ�ռ䲿�ֵ���ʵ��ʼ��ַ
    void *pAppendAddr = (char*)pAddr + _pHead->_iTotalSize;

    //��չ�Ĳ��ֳ�ʼ��, ע������p����delete, ���ϵͳ��ʱ���ѭ��delete���з�����
    MemMultiChunkAllocator *p = new MemMultiChunkAllocator();
    p->create(pAppendAddr, iSize - _pHead->_iTotalSize, _pHead->_iMinBlockSize, _pHead->_iMaxBlockSize, _pHead->_fFactor);

    //��չ�������ӵ����һ����������
    MemMultiChunkAllocator *palloc = lastAlloc();
    if(palloc)
    {
        palloc->_pHead->_iNext  = (char*)pAppendAddr - (char*)palloc->_pHead;
        palloc->_nallocator     = p;
    }
    else
    {
        _pHead->_iNext  = (char*)pAppendAddr - (char*)_pHead;
        _nallocator     = p;
    }

    assert(_pHead->_iNext == _pHead->_iSize);

    //�ܼƴ�С
    _pHead->_iTotalSize = iSize;
}

void* MemMultiChunkAllocator::allocate(size_t iNeedSize, size_t &iAllocSize)
{
    size_t iIndex;
    return allocate2(iNeedSize, iAllocSize, iIndex);
}

void *MemMultiChunkAllocator::allocate2(size_t iNeedSize, size_t &iAllocSize, size_t &iIndex)
{
    void *p = NULL;
    iIndex  = 0;

    for(size_t i = 0; i < _allocator.size(); i++)
    {
        //���ȷ����С�ոճ�����
        if(_allocator[i]->getBlockSize() >= iNeedSize)
        {
            size_t n;
            p = _allocator[i]->allocate2(n);
            if(p != NULL)
            {
                iAllocSize = _vBlockSize[i];
                iIndex     += i * getBlockCount() + n;
                return p;
            }
        }
    }

    //û�б����ݸ�������ݿ���
    for(size_t i = _allocator.size(); i != 0 ; i--)
    {
        //���ȷ����С�ո�С�ڵ�
        if(_allocator[i-1]->getBlockSize() < iNeedSize)
        {
            size_t n;
            p = _allocator[i-1]->allocate2(n);
            if(p != NULL)
            {
                iAllocSize = _vBlockSize[i-1];
                iIndex     += (i - 1) * getBlockCount() + n;
                return p;
            }
        }
    }

    //��������չ�����ռ�, ע������ǵݹ��, ���ֻ��Ҫ����һ����Ϳ�����
    if(_nallocator)
    {
        p = _nallocator->allocate2(iNeedSize, iAllocSize, iIndex);
        if(p != NULL)
        {
            iIndex     += _iAllIndex;
            return p;
        }
    }

    return NULL;
}

void MemMultiChunkAllocator::deallocate(void *pAddr)
{
    if(pAddr < (void*)((char*)_pHead + _pHead->_iSize))
    {
        char *pChunkBegin = (char*)_pChunk;

        for(size_t i = 0; i < _vBlockSize.size(); i++)
        {
            pChunkBegin += _allocator[i]->getMemSize();
//            pChunkBegin += MemChunkAllocator::getHeadSize() + MemChunk::calcMemSize(_vBlockSize[i], _iBlockCount);

            if((char*)pAddr < pChunkBegin)
            {
                _allocator[i]->deallocate(pAddr);
                return;
            }
        }

        assert(false);
    }
    else
    {
        if(_nallocator)
        {
            _nallocator->deallocate(pAddr);
            return;
        }
    }

    assert(false);
}

void MemMultiChunkAllocator::deallocate2(size_t iIndex)
{
	for(size_t i = 0; i < _allocator.size(); i++)
	{
		if(iIndex <= getBlockCount())
		{
			_allocator[i]->deallocate2(iIndex);
			return;
		}
        iIndex -= getBlockCount();
	}

	if(_nallocator)
	{
		_nallocator->deallocate2(iIndex);
		return;
	}

    assert(false);
}

void* MemMultiChunkAllocator::getAbsolute(size_t iIndex)
{
	if(iIndex == 0)
	{
		return NULL;
	}

    size_t n = _iAllIndex;
    if(iIndex <= n)
    {
        size_t i = (iIndex - 1) / getBlockCount();
        iIndex   -= i * getBlockCount();
		return _allocator[i]->getAbsolute(iIndex);
    }
    else
    {
        iIndex -= n;
    }

	if(_nallocator)
	{
		return _nallocator->getAbsolute(iIndex);
	}

    assert(false);

	return NULL;
}

size_t MemMultiChunkAllocator::getRelative(void *pAddr)
{
	if(pAddr == NULL)
	{
		return 0;
	}

    if(pAddr < (char*)_pHead + _pHead->_iSize)
    {
		for(size_t i = 0; i < _vBlockSize.size(); i++)
		{
			if((char*)pAddr < ((char*)_allocator[i]->getHead() + _allocator[i]->getMemSize()))
			{
                //ע��:������1��ʼ����
				return i * getBlockCount() + _allocator[i]->getRelative(pAddr);
			}
		}
        assert(false);
	}
	else
	{
		if(_nallocator)
		{
			return _iAllIndex + _nallocator->getRelative((char*)pAddr);
		}
	}

	return 0;
}

}
