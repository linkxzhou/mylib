#pragma once

// q_pack.h — Minimal length-prefixed binary serialization.
//
// Wire format (per field):
//   [uint32_t length (network byte order)] [length bytes of data]
//
// This is a drop-in replacement for the legacy PackIn / PackOut that
// tc_hashmap, tc_hashmap_compact, tc_multi_hashmap, and tc_rbtree depend on.
//
// Thread safety: NOT thread-safe; do not share instances across threads.

#include "tinylib_exception.h"

#include <arpa/inet.h>
#include <cstring>
#include <stdexcept>
#include <string>

namespace tinylib {

// ---- Exception -----------------------------------------------------------------

struct PackException : public Exception {
  explicit PackException(const std::string& msg) : Exception(msg) {}
  ~PackException() noexcept override = default;
};

// ---- PackIn  (serializer) ------------------------------------------------------

/**
 * @brief Serialize strings into a length-prefixed byte buffer.
 *
 * Usage:
 *   PackIn pi;
 *   pi << key << value;
 *   const std::string& buf = pi.topacket();
 */
class PackIn {
 public:
  PackIn() = default;

  /** Append a string field (4-byte network-order length + raw bytes). */
  PackIn& operator<<(const std::string& s) {
    uint32_t len = htonl(static_cast<uint32_t>(s.size()));
    buf_.append(reinterpret_cast<const char*>(&len), sizeof(len));
    buf_.append(s);
    return *this;
  }

  /** Return the serialized buffer. */
  const std::string& topacket() const { return buf_; }

  /** Return the current serialized length. */
  size_t length() const { return buf_.size(); }

  /** Clear the buffer for reuse. */
  void clear() { buf_.clear(); }

 private:
  std::string buf_;
};

// ---- PackOut (deserializer) ---------------------------------------------------

/**
 * @brief Deserialize strings from a length-prefixed byte buffer.
 *
 * Usage:
 *   PackOut po(buf.c_str(), buf.size());
 *   std::string key, value;
 *   po >> key >> value;
 *
 * @throws PackException on buffer underrun or corrupted length.
 */
class PackOut {
 public:
  PackOut(const char* data, size_t len)
      : data_(data), size_(len), pos_(0) {}

  /** Read the next string field. */
  PackOut& operator>>(std::string& s) {
    if (pos_ + sizeof(uint32_t) > size_) {
      throw PackException("PackOut: buffer underrun reading length");
    }

    uint32_t net_len = 0;
    memcpy(&net_len, data_ + pos_, sizeof(net_len));
    pos_ += sizeof(net_len);

    uint32_t len = ntohl(net_len);

    if (pos_ + len > size_) {
      throw PackException("PackOut: buffer underrun reading data");
    }

    s.assign(data_ + pos_, len);
    pos_ += len;
    return *this;
  }

  /** Number of bytes remaining. */
  size_t remaining() const { return size_ - pos_; }

 private:
  const char* data_;
  size_t      size_;
  size_t      pos_;
};

// Compatibility aliases for legacy code

} // namespace tinylib
