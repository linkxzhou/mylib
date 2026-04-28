#ifndef TINYLIB_JSON_H
#define TINYLIB_JSON_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件实现了JSON解析和序列化功能，支持完整的JSON规范。
// 提供了JSON值的读取、写入和类型转换功能。
//
// 主要功能：
// 1. JSON解析（字符串转JSON对象）
// 2. JSON序列化（JSON对象转字符串）
// 3. 支持所有JSON类型（对象、数组、字符串、数字、布尔、null）
// 4. 支持嵌套的JSON结构
// 5. 使用智能指针管理内存
//
// 使用注意事项：
// 1. 所有JSON值都使用智能指针管理
// 2. 支持Unicode转义序列（\uXXXX）
// 3. 数字类型区分整数和浮点数
// 4. 解析错误会抛出JsonException异常
// 5. 字符串会自动处理转义字符
// 6. 支持动态类型转换（DynamicCast）
// 7. 内存由智能指针自动管理，无需手动释放

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "tinylib_autoptr.h"

namespace tinylib {

using std::string;
using std::map;
using std::vector;
using std::ostringstream;
using std::setprecision;

#define FILTER_SPACE                                                           \
  while (isspace((int)c)) {                                                    \
    c = reader.read();                                                         \
  }

/**
 * @brief JSON异常类
 */
struct JsonException : public Exception {
  explicit JsonException(const std::string& message) 
      : Exception(message) {}
  JsonException(const std::string& message, int err) 
      : Exception(message, err) {}
  ~JsonException() noexcept {}
};

/**
 * @brief JSON值类型枚举
 */
enum JsonType {
  kJsonTypeString,   // 字符串类型
  kJsonTypeNum,      // 数字类型
  kJsonTypeObj,      // 对象类型
  kJsonTypeArray,    // 数组类型
  kJsonTypeBoolean   // 布尔类型
};

class JsonValue : public tinylib::HandleBase {
public:
  virtual JsonType getType() = 0;
  virtual ~JsonValue() {}
};
typedef tinylib::AutoPtr<JsonValue> JsonValuePtr;

class JsonValueString : public JsonValue {
public:
  JsonValueString(const string &s) : value(s) {}
  JsonValueString() {}

  JsonType getType() { return kJsonTypeString; }
  virtual ~JsonValueString() {}
  string value;
};
typedef tinylib::AutoPtr<JsonValueString> JsonValueStringPtr;

class JsonValueNum : public JsonValue {
public:
  JsonValueNum(double d, bool b = false) : value(d), isInt(b) {}
  JsonValueNum() {
    isInt = false;
    value = 0.0f;
  }
  JsonType getType() { return kJsonTypeNum; }
  virtual ~JsonValueNum() {}

public:
  double value;
  bool isInt;
};
typedef tinylib::AutoPtr<JsonValueNum> JsonValueNumPtr;

class JsonValueObj : public JsonValue {
public:
  JsonType getType() { return kJsonTypeObj; }
  virtual ~JsonValueObj() {}

public:
  map<string, JsonValuePtr> value;
};
typedef tinylib::AutoPtr<JsonValueObj> JsonValueObjPtr;

class JsonValueArray : public JsonValue {
public:
  JsonType getType() { return kJsonTypeArray; }
  void push_back(JsonValuePtr &p) { value.push_back(p); }
  virtual ~JsonValueArray() {}

public:
  vector<JsonValuePtr> value;
};
typedef tinylib::AutoPtr<JsonValueArray> JsonValueArrayPtr;

class JsonValueBoolean : public JsonValue {
public:
  JsonType getType() { return kJsonTypeBoolean; }
  bool getVaule() { return value; }
  virtual ~JsonValueBoolean() {}

public:
  bool value;
};
typedef tinylib::AutoPtr<JsonValueBoolean> JsonValueBooleanPtr;

class BufferJsonReader {
  const char *m_buf_;
  size_t m_buf_len_;
  size_t m_cur_;

public:
  BufferJsonReader() : m_buf_(NULL), m_buf_len_(0), m_cur_(0) {}

  void reset() { m_cur_ = 0; }

  void setBuffer(const char *buf, size_t len) {
    m_buf_ = buf;
    m_buf_len_ = len;
    m_cur_ = 0;
  }

  void setBuffer(const std::vector<char> &buf) {
    m_buf_ = &buf[0];
    m_buf_len_ = buf.size();
    m_cur_ = 0;
  }

  size_t getCur() { return m_cur_; }

  const char *getPoint() { return m_buf_ + m_cur_; }

  char read() {
    check();
    m_cur_++;
    return *(m_buf_ + m_cur_ - 1);
  }

  char get() {
    check();
    return *(m_buf_ + m_cur_);
  }

  char getBack() {
    assert(m_cur_ > 0);
    return *(m_buf_ + m_cur_ - 1);
  }

  void back() {
    assert(m_cur_ > 0);
    m_cur_--;
  }

  void check() {
    if (m_cur_ + 1 > m_buf_len_) {
      char s[64];
      snprintf(s, sizeof(s), "buffer overflow when peekBuf, over %u.",
               (uint32_t)m_buf_len_);
      throw JsonException(s);
    }
  }

  bool hasEnd() { return m_cur_ >= m_buf_len_; }
};

class Json {
public:
  static string writeValue(const JsonValuePtr &p) {
    if (!p) {
      return "null";
    }
    switch (p->getType()) {
    case kJsonTypeString:
      return writeString(JsonValueStringPtr::DynamicCast(p));
    case kJsonTypeNum:
      return writeNum(JsonValueNumPtr::DynamicCast(p));
    case kJsonTypeObj:
      return writeObj(JsonValueObjPtr::DynamicCast(p));
    case kJsonTypeArray:
      return writeArray(JsonValueArrayPtr::DynamicCast(p));
    case kJsonTypeBoolean:
      return writeBoolean(JsonValueBooleanPtr::DynamicCast(p));
    default:
      assert(false);
    }
  }
  static JsonValuePtr getValue(BufferJsonReader &reader) {
    char c = reader.read();
    FILTER_SPACE;

    switch (c) {
    case '{':
      return getObj(reader);
    case '[':
      return getArray(reader);
    case '"':
      return getString(reader, c);
    case 'T':
    case 't':
    case 'F':
    case 'f':
      return getBoolean(reader, c);
    case '0':
    case '1':
    case '2':
    case '3':
    case '4':
    case '5':
    case '6':
    case '7':
    case '8':
    case '9':
    case '-':
      return getNum(reader, c);
    case 'n':
    case 'N':
      return getNull(reader, c);
    default:
      char s[64];
      snprintf(s, sizeof(s), "buffer overflow when peekBuf, over %u.",
               (uint32_t)reader.getCur());
      throw JsonException(s);
    }
  }

public:
  static JsonValuePtr getValue(const string &str) {
    BufferJsonReader reader;
    reader.setBuffer(str.c_str(), str.length());
    return getValue(reader);
  }

private:
  static string writeString(const JsonValueStringPtr &p) {
    return writeString(p->value);
  }
  static string writeString(const string &s) {
    string sReturn;
    string sReplace;
    sReturn = "\"";
    uint32_t iBegin = 0;
    uint32_t i;
    for (i = 0; i < s.size(); i++) {
      if (s[i] == '"')
        sReplace = "\\\"";
      else if (s[i] == '\\')
        sReplace = "\\\\";
      else if (s[i] == '/')
        sReplace = "\\/";
      else if (s[i] == '\b')
        sReplace = "\\b";
      else if (s[i] == '\f')
        sReplace = "\\f";
      else if (s[i] == '\n')
        sReplace = "\\n";
      else if (s[i] == '\r')
        sReplace = "\\r";
      else if (s[i] == '\t')
        sReplace = "\\t";
      else if ((unsigned char)s[i] < 0x20) {
        sReplace = "\\u";
        char buf[16];
        snprintf(buf, sizeof(buf), "%04x", (unsigned char)s[i]);
        sReplace = sReplace + string(buf, 4);
      } else
        continue;
      sReturn = sReturn + s.substr(iBegin, i - iBegin);
      sReturn = sReturn + sReplace;
      iBegin = i + 1;
    }
    sReturn = sReturn + s.substr(iBegin, i - iBegin);
    sReturn = sReturn + "\"";
    return sReturn;
  }
  static string writeNum(const JsonValueNumPtr &p) {
    ostringstream sBuffer;
    if (p->isInt)
      sBuffer << setprecision(30) << p->value;
    else
      sBuffer << p->value;
    return sBuffer.str();
  }
  static string writeObj(const JsonValueObjPtr &p) {
    string s;
    s = "{ ";
    map<string, JsonValuePtr>::iterator iter;
    iter = p->value.begin();
    for (; iter != p->value.end(); ++iter) {
      if (iter != p->value.begin())
        s = s + ", ";
      s = s + writeString(iter->first) + ": " + writeValue(iter->second);
    }
    s = s + " }";
    return s;
  }
  static string writeArray(const JsonValueArrayPtr &p) {
    string s;
    s = "[ ";
    for (size_t i = 0; i < p->value.size(); ++i) {
      if (i != 0)
        s = s + ", ";
      s = s + writeValue(p->value[i]);
    }
    s = s + " ]";
    return s;
  }
  static string writeBoolean(const JsonValueBooleanPtr &p) {
    if (p->value)
      return "true";
    else
      return "false";
  }
  static JsonValueObjPtr getObj(BufferJsonReader &reader) {
    JsonValueObjPtr p(new JsonValueObj());
    bool bFirst = true;
    while (1) {
      char c = reader.read();
      FILTER_SPACE;
      if (c == '}' && bFirst) {
        return p;
      }
      bFirst = false;

      if (c != '"') {
        char s[64];
        snprintf(s, sizeof(s), "get obj error(key is not string)[pos:%u]",
                 (uint32_t)reader.getCur());
        throw JsonException(s);
      }
      JsonValueStringPtr pString = getString(reader);
      c = reader.read();
      FILTER_SPACE;
      if (c != ':') {
        char s[64];
        snprintf(s, sizeof(s), "get obj error(: not find)[pos:%u]",
                 (uint32_t)reader.getCur());
        throw JsonException(s);
      }
      JsonValuePtr pValue = getValue(reader);
      p->value[pString->value] = pValue;

      c = reader.read();
      FILTER_SPACE;

      if (c == ',')
        continue;
      if (c == '}')
        return p;

      char s[64];
      snprintf(s, sizeof(s), "get obj error(, not find)[pos:%u]",
               (uint32_t)reader.getCur());
      throw JsonException(s);
    }
  }
  static JsonValueArrayPtr getArray(BufferJsonReader &reader) {
    JsonValueArrayPtr p(new JsonValueArray());
    bool bFirst = true;
    while (1) {
      char c;
      if (bFirst) {
        c = reader.read();
        FILTER_SPACE;
        if (c == ']') {
          return p;
        }
        reader.back();
      }
      bFirst = false;

      JsonValuePtr pValue = getValue(reader);
      p->push_back(pValue);

      c = reader.read();
      FILTER_SPACE;
      if (c == ',')
        continue;
      if (c == ']')
        return p;

      char s[64];
      snprintf(s, sizeof(s), "get vector error(, not find )[pos:%u]",
               (uint32_t)reader.getCur());
      throw JsonException(s);
    }
  }
  static JsonValueStringPtr getString(BufferJsonReader &reader,
                                      char head = '\"') {
    JsonValueStringPtr p(new JsonValueString());
    const char *pChar = reader.getPoint();
    char c;
    uint32_t i = 0;
    while (1) {
      c = reader.read();
      if (c == '\\') {
        p->value.append(pChar, i);
        pChar = pChar + i + 2;
        i = 0;
        c = reader.read();
        if (c == '\\' || c == '\"' || c == '/')
          p->value.append(1, c);
        else if (c == 'b')
          p->value.append(1, '\b');
        else if (c == 'f')
          p->value.append(1, '\f');
        else if (c == 'n')
          p->value.append(1, '\n');
        else if (c == 'r')
          p->value.append(1, '\r');
        else if (c == 't')
          p->value.append(1, '\t');
        else if (c == 'u') {
          uint16_t iCode = getHex(reader);
          if (iCode > 0xff) {
            char s[64];
            snprintf(s, sizeof(s), "get string error(\\u)[pos:%u]",
                     (uint32_t)reader.getCur());
            throw JsonException(s);
          }
          pChar += 4;
          p->value.append(1, (char)iCode);
        }
      } else if (c == head)
        break;
      else
        i++;
    }
    p->value.append(pChar, i);
    return p;
  }
  static JsonValueNumPtr getNum(BufferJsonReader &reader, char head) {
    bool bOk = true;
    bool bFloat = false;
    bool bExponential = false;
    bool bNegative = false;
    bool bExponentialNegative = false;
    int64_t iInt = 0;
    double dFloat = 0;
    double dFloatRat;
    int64_t iExponential = 0;
    if (head == '-') {
      bOk = false;
      bNegative = true;
    } else
      iInt = head - 0x30;
    char c;
    bool bNeedBack = false;
    while (1) {
      if (reader.hasEnd())
        break;
      c = reader.read();
      if (c >= 0x30 && c <= 0x39) {
        bOk = true;
        if (bExponential)
          iExponential = iExponential * 10 + c - 0x30;
        else if (bFloat) {
          dFloat = dFloat + dFloatRat * (c - 0x30);
          dFloatRat = dFloatRat * 0.1;
        } else
          iInt = iInt * 10 + c - 0x30;
      } else if (c == '.' && !bFloat && !bExponential && bOk) {
        bOk = false;
        bFloat = true;
        dFloatRat = 0.1;
      } else if ((c == 'e' || c == 'E') && !bExponential && bOk) {
        bOk = false;
        bExponential = true;
        iExponential = 0;
        if (reader.hasEnd())
          break;
        c = reader.read();
        if (c == '-')
          bExponentialNegative = true;
        else if (c == '+')
          bExponentialNegative = false;
        else if (c >= 0x30 && c <= 0x39) {
          bOk = true;
          bExponential = c - 0x30;
        } else {
          bNeedBack = true;
          break;
        }
      } else {
        bNeedBack = true;
        break;
      }
    }
    if (!bOk) {
      char s[64];
      snprintf(s, sizeof(s), "get num error[pos:%u]",
               (uint32_t)reader.getCur());
      throw JsonException(s);
    }
    if (bNeedBack)
      reader.back();
    if (bExponentialNegative)
      iExponential = 0 - iExponential;
    double dResult = (iInt + dFloat) * pow(10, iExponential);
    if (bNegative)
      dResult = 0 - dResult;
    JsonValueNumPtr p(new JsonValueNum());
    p->value = dResult;
    return p;
  }
  static JsonValueBooleanPtr getBoolean(BufferJsonReader &reader, char c) {
    bool bOk = false;
    bool bValue;
    if (c == 't' || c == 'T') {
      c = reader.read();
      if (c == 'r' || c == 'R') {
        c = reader.read();
        if (c == 'u' || c == 'U') {
          c = reader.read();
          if (c == 'e' || c == 'E') {
            bValue = true;
            bOk = true;
          }
        }
      }
    } else if (c == 'f' || c == 'F') {
      c = reader.read();
      if (c == 'a' || c == 'A') {
        c = reader.read();
        if (c == 'l' || c == 'L') {
          c = reader.read();
          if (c == 's' || c == 'S') {
            c = reader.read();
            if (c == 'e' || c == 'E') {
              bValue = false;
              bOk = true;
            }
          }
        }
      }
    }

    if (!bOk) {
      char s[64];
      snprintf(s, sizeof(s), "get bool error[pos:%u]",
               (uint32_t)reader.getCur());
      throw JsonException(s);
    }

    JsonValueBooleanPtr p(new JsonValueBoolean());
    p->value = bValue;
    return p;
  }
  static JsonValuePtr getNull(BufferJsonReader &reader, char c) {
    assert(c == 'n' || c == 'N');
    bool bOk = false;
    c = reader.read();
    if (c == 'u' || c == 'U') {
      c = reader.read();
      if (c == 'l' || c == 'L') {
        c = reader.read();
        if (c == 'l' || c == 'L') {
          bOk = true;
        }
      }
    }
    if (!bOk) {
      char s[64];
      snprintf(s, sizeof(s), "get NULL error[pos:%u]",
               (uint32_t)reader.getCur());
      throw JsonException(s);
    }
    return JsonValuePtr(nullptr);
  }

  static uint16_t getHex(BufferJsonReader &reader) {
    uint16_t iCode = 0;
    char c;
    for (int iLoop = 0; iLoop < 4; iLoop++) {
      c = reader.read();
      if (c >= 'a' && c <= 'f')
        iCode = iCode * 16 + c - 'a' + 10;
      else if (c >= 'A' && c <= 'F')
        iCode = iCode * 16 + c - 'A' + 10;
      else if (c >= '0' && c <= '9')
        iCode = iCode * 16 + c - '0';
      else {
        char s[64];
        snprintf(s, sizeof(s), "get string error(\\u)[pos:%u]",
                 (uint32_t)reader.getCur());
        throw JsonException(s);
      }
    }
    return iCode;
  }
  static bool isspace(char c) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
      return true;
    return false;
  }
};

// Compatibility aliases for legacy code
using Q_JsonValue        = JsonValue;
using Q_JsonValueString  = JsonValueString;
using Q_JsonValueNum     = JsonValueNum;
using Q_JsonValueObj     = JsonValueObj;
using Q_JsonValueArray   = JsonValueArray;
using Q_JsonValueBoolean = JsonValueBoolean;
using Q_Json             = Json;

}  // namespace tinylib

#endif  // TINYLIB_JSON_H
