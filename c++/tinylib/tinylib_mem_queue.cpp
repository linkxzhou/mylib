#include "tinylib_mem_queue.h"
#include <cassert>
#include <cstring>
#include <limits>
#include <string>

namespace tinylib {

MemQueue::MemQueue()
    : ctrl_block_(nullptr), addr_(nullptr), size_(0), modify_head_(nullptr) {}

void MemQueue::Create(void* addr, size_t size) {
  assert(addr);
  assert(size != 0);

  size_         = size;
  ctrl_block_   = reinterpret_cast<ControlBlock*>(addr);
  modify_head_  = reinterpret_cast<ModifyHead*>(
      static_cast<char*>(addr) + sizeof(ControlBlock));
  addr_         = static_cast<char*>(addr) + sizeof(ControlBlock) + sizeof(ModifyHead);

  ctrl_block_->mem_size   = size;
  ctrl_block_->top_index  = 0;
  ctrl_block_->bot_index  = 0;
  ctrl_block_->pop_count  = 0;
  ctrl_block_->push_count = 0;
}

void MemQueue::Connect(void* addr, size_t size) {
  assert(addr);
  ctrl_block_  = reinterpret_cast<ControlBlock*>(addr);
  assert(size == ctrl_block_->mem_size);

  size_        = ctrl_block_->mem_size;
  modify_head_ = reinterpret_cast<ModifyHead*>(
      static_cast<char*>(addr) + sizeof(ControlBlock));
  addr_        = static_cast<char*>(addr) + sizeof(ControlBlock) + sizeof(ModifyHead);
}

bool MemQueue::IsFull(size_t data_size) {
  DoUpdate();
  size_t top = ctrl_block_->top_index;
  size_t bot = ctrl_block_->bot_index;
  if (top < bot) return (top + sizeof(size_t) + data_size >= bot);
  if (top > bot) return (top + sizeof(size_t) + data_size >= bot + QueueSize());
  return false;
}

bool MemQueue::IsEmpty() {
  DoUpdate();
  return ctrl_block_->top_index == ctrl_block_->bot_index;
}

size_t MemQueue::QueueSize() {
  DoUpdate();
  return size_ - sizeof(ControlBlock) - sizeof(ModifyHead);
}

size_t MemQueue::ElementCount() {
  DoUpdate();
  size_t push = ctrl_block_->push_count;
  size_t pop  = ctrl_block_->pop_count;
  if (push >= pop) return push - pop;
  return std::numeric_limits<size_t>::max() - pop + push;
}

bool MemQueue::PopFront(std::string& out) {
  if (IsEmpty()) return false;
  DoUpdate();

  char* data = static_cast<char*>(addr_);
  size_t qs  = QueueSize();
  size_t bot = ctrl_block_->bot_index;

  if (bot + sizeof(size_t) <= qs) {
    size_t isize;
    memcpy(&isize, data + bot, sizeof(size_t));
    out.reserve(isize);
    if (bot + sizeof(size_t) + isize <= qs) {
      out.assign(data + bot + sizeof(size_t), isize);
      Update(&ctrl_block_->bot_index, bot + sizeof(size_t) + isize);
    } else {
      size_t left = qs - bot - sizeof(size_t);
      out.assign(data + bot + sizeof(size_t), left);
      out.append(data, isize - left);
      Update(&ctrl_block_->bot_index, isize - left);
    }
  } else {
    size_t isize;
    size_t left = qs - bot;
    memcpy(&isize, data + bot, left);
    memcpy(reinterpret_cast<char*>(&isize) + left, data, sizeof(size_t) - left);
    out.assign(data + sizeof(size_t) - left, isize);
    Update(&ctrl_block_->bot_index, isize + sizeof(size_t) - left);
  }

  Update(&ctrl_block_->pop_count, ctrl_block_->pop_count + 1);
  DoUpdate(true);
  return true;
}

bool MemQueue::PushBack(const std::string& in) {
  return PushBack(in.c_str(), in.size());
}

bool MemQueue::PushBack(const char* data, size_t data_size) {
  if (IsFull(data_size)) return false;
  DoUpdate();

  char* buf  = static_cast<char*>(addr_);
  size_t qs  = QueueSize();
  size_t top = ctrl_block_->top_index;

  if (top + sizeof(size_t) + data_size <= qs) {
    memcpy(buf + top, &data_size, sizeof(size_t));
    memcpy(buf + top + sizeof(size_t), data, data_size);
    Update(&ctrl_block_->top_index, top + sizeof(size_t) + data_size);
  } else {
    size_t left = qs - top;
    if (left < sizeof(size_t)) {
      if (left > 0) memcpy(buf + top, &data_size, left);
      memcpy(buf, reinterpret_cast<const char*>(&data_size) + left,
             sizeof(size_t) - left);
      memcpy(buf + sizeof(size_t) - left, data, data_size);
      Update(&ctrl_block_->top_index, data_size + sizeof(size_t) - left);
    } else {
      memcpy(buf + top, &data_size, sizeof(size_t));
      size_t left1 = left - sizeof(size_t);
      if (left1 > 0) memcpy(buf + top + sizeof(size_t), data, left1);
      memcpy(buf, data + left1, data_size - left1);
      Update(&ctrl_block_->top_index, data_size - left1);
    }
  }

  Update(&ctrl_block_->push_count, ctrl_block_->push_count + 1);
  DoUpdate(true);
  return true;
}

void MemQueue::DoUpdate(bool do_copy) {
  if (do_copy) {
    modify_head_->modify_status = 2;
  }

  if (modify_head_->modify_status == 1) {
    // partial write: reset
    modify_head_->now_index = 0;
    for (size_t i = 0; i < sizeof(modify_head_->modify_data) / sizeof(ModifyData); i++) {
      modify_head_->modify_data[i].modify_addr  = 0;
      modify_head_->modify_data[i].bytes        = 0;
      modify_head_->modify_data[i].modify_value = 0;
    }
    modify_head_->modify_status = 0;
  } else if (modify_head_->modify_status == 2) {
    // flush pending writes
    for (size_t i = 0; i < modify_head_->now_index; i++) {
      auto& m = modify_head_->modify_data[i];
      char* base = reinterpret_cast<char*>(ctrl_block_);
      if (m.bytes == sizeof(size_t)) {
        *reinterpret_cast<size_t*>(base + m.modify_addr) = m.modify_value;
      } else if (m.bytes == sizeof(bool)) {
        *reinterpret_cast<bool*>(base + m.modify_addr) = static_cast<bool>(m.modify_value);
      } else {
        assert(false);
      }
    }
    modify_head_->now_index     = 0;
    modify_head_->modify_status = 0;
  }
}

void MemQueue::Update(void* modify_addr, size_t modify_value) {
  modify_head_->modify_status = 1;
  auto& slot = modify_head_->modify_data[modify_head_->now_index];
  slot.modify_addr  = static_cast<size_t>(
      static_cast<char*>(modify_addr) - reinterpret_cast<char*>(ctrl_block_));
  slot.modify_value = modify_value;
  slot.bytes        = sizeof(modify_value);
  modify_head_->now_index++;
  assert(modify_head_->now_index <
         sizeof(modify_head_->modify_data) / sizeof(ModifyData));
}

void MemQueue::Update(void* modify_addr, bool modify_value) {
  modify_head_->modify_status = 1;
  auto& slot = modify_head_->modify_data[modify_head_->now_index];
  slot.modify_addr  = static_cast<size_t>(
      static_cast<char*>(modify_addr) - reinterpret_cast<char*>(ctrl_block_));
  slot.modify_value = static_cast<size_t>(modify_value);
  slot.bytes        = sizeof(modify_value);
  modify_head_->now_index++;
  assert(modify_head_->now_index <
         sizeof(modify_head_->modify_data) / sizeof(ModifyData));
}

}  // namespace tinylib
