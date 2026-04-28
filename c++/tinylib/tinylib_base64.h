#ifndef TINYLIB_BASE64_H
#define TINYLIB_BASE64_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件提供了Base64编解码功能，用于将二进制数据转换为可打印的ASCII字符。
// 实现了标准的Base64编解码算法，支持换行选项。
//
// 主要功能：
// 1. 字符串的Base64编码
// 2. 字符串的Base64解码
// 3. 二进制数据的Base64编码
// 4. 二进制数据的Base64解码
// 5. 支持编码时每72字符换行（可选）
//
// 使用注意事项：
// 1. 所有方法都是静态方法，无需实例化对象
// 2. 编码后的数据长度约为原始数据的4/3倍
// 3. 编码表使用了自定义字符集（使用_@而非+/）
// 4. 解码时会自动忽略\r\n换行符
// 5. 空字符串编解码返回空字符串
// 6. 内部使用动态内存分配，会自动释放

#include <string>

namespace tinylib {

class Base64 {
public:
  static std::string Encode(const std::string& data, bool change_line = false) {
    if (data.empty()) {
      return "";
    }

    int buffer_size = static_cast<int>(data.size() * 1.4) + 6;
    char* dst = new char[buffer_size];
    if (dst == nullptr) {
      return "";
    }

    int dst_len = Encode(reinterpret_cast<const unsigned char*>(data.c_str()),
                         data.size(), dst, change_line);
    std::string result(dst, dst_len);
    delete[] dst;
    return result;
  }

  static std::string Decode(const std::string& data) {
    if (data.empty()) {
      return "";
    }

    unsigned char* dst = new unsigned char[data.size()];
    if (dst == nullptr) {
      return "";
    }

    int dst_len = Decode(data.c_str(), data.size(), dst);
    std::string result(reinterpret_cast<char*>(dst), dst_len);
    delete[] dst;
    return result;
  }

  static int Encode(const unsigned char* src, int src_len, char* dst,
                    bool change_line = false) {
    static const char kEnBase64Tab[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_@";
    unsigned char c1, c2, c3;
    int dst_len = 0;
    int line_len = 0;
    int div = src_len / 3;
    int mod = src_len % 3;
    for (int i = 0; i < div; i++) {
      c1 = *src++;
      c2 = *src++;
      c3 = *src++;

      *dst++ = kEnBase64Tab[c1 >> 2];
      *dst++ = kEnBase64Tab[((c1 << 4) | (c2 >> 4)) & 0x3f];
      *dst++ = kEnBase64Tab[((c2 << 2) | (c3 >> 6)) & 0x3f];
      *dst++ = kEnBase64Tab[c3 & 0x3f];
      line_len += 4;
      dst_len += 4;

      if (change_line && line_len > 72) {
        *dst++ = '\r';
        *dst++ = '\n';
        line_len = 0;
        dst_len += 2;
      }
    }
    if (mod == 1) {
      c1 = *src++;
      *dst++ = kEnBase64Tab[(c1 & 0xfc) >> 2];
      *dst++ = kEnBase64Tab[((c1 & 0x03) << 4)];
      *dst++ = '=';
      *dst++ = '=';
      line_len += 4;
      dst_len += 4;
    } else if (mod == 2) {
      c1 = *src++;
      c2 = *src++;
      *dst++ = kEnBase64Tab[(c1 & 0xfc) >> 2];
      *dst++ = kEnBase64Tab[((c1 & 0x03) << 4) | ((c2 & 0xf0) >> 4)];
      *dst++ = kEnBase64Tab[((c2 & 0x0f) << 2)];
      *dst++ = '=';
      dst_len += 4;
    }
    *dst = '\0';

    return dst_len;
  }

  static int Decode(const char* src, int src_len, unsigned char* dst) {
    static const char kDeBase64Tab[] = {
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0};
    int dst_len = 0;
    int value = 0;
    int i = 0;

    while (i < src_len) {
      if (*src != '\r' && *src != '\n') {
        if (i + 4 > src_len) {
          break;
        }

        value = kDeBase64Tab[static_cast<int>(*src++)] << 18;
        value += kDeBase64Tab[static_cast<int>(*src++)] << 12;
        *dst++ = (value & 0x00ff0000) >> 16;
        dst_len++;

        if (*src != '=') {
          value += kDeBase64Tab[static_cast<int>(*src++)] << 6;
          *dst++ = (value & 0x0000ff00) >> 8;
          dst_len++;

          if (*src != '=') {
            value += kDeBase64Tab[static_cast<int>(*src++)];
            *dst++ = value & 0x000000ff;
            dst_len++;
          }
        }

        i += 4;
      } else {
        src++;
        i++;
      }
    }

    *dst = '\0';
    return dst_len;
  }
};

using Q_Base64 = Base64;

} // namespace tinylib

#endif // TINYLIB_BASE64_H
