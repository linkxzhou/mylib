#ifndef TINYLIB_COMMON_H_
#define TINYLIB_COMMON_H_

#ifndef __USE_XOPEN
#define __USE_XOPEN
#endif

#include "tinylib_loki.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <errno.h>
#include <fcntl.h>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stack>
#include <stdarg.h>
#include <stdexcept>
#include <stdint.h>
#include <stdlib.h>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace tinylib {

class Common {
public:
  static std::string Trim(const std::string &str, const std::string &chars = " \r\n\t",
                          bool is_char = true);

  static std::string TrimLeft(const std::string &str, const std::string &chars = " \r\n\t",
                              bool is_char = true);

  static std::string TrimRight(const std::string &str, const std::string &chars = " \r\n\t",
                               bool is_char = true);

  static std::string ToLower(const std::string &str);

  static std::string ToUpper(const std::string &str);

  static bool IsDigit(const std::string &input);

  static int StringToTm(const std::string &str, const std::string &format,
                        struct tm &time_tm);

  static int StringGmtToTm(const std::string &str, struct tm &time_tm);

  static std::string TmToString(const struct tm &time_tm,
                                const std::string &format = "%Y%m%d%H%M%S");

  static std::string TmToString(const time_t &t, const std::string &format = "%Y%m%d%H%M%S");

  static std::string NowToString(const std::string &format = "%Y%m%d%H%M%S");

  static std::string TmToGmtString(const struct tm &time_tm);

  static std::string TmToGmtString(const time_t &t);

  static std::string NowToGmtString();

  static std::string NowDateToString();

  static std::string NowTimeToString();

  static int64_t NowToMilliseconds();

  static int64_t NowToMicroseconds();

  template <typename T>
  static T StringTo(const std::string &str);

  template <typename T>
  static T StringTo(const std::string &str, const std::string &default_value);

  template <typename T>
  static std::vector<T> SeparateString(const std::string &str, const std::string &separator,
                                       bool with_empty = false);

  template <typename T>
  static std::string ToString(const T &value);

  template <typename T>
  static std::string ToString(const std::vector<T> &vec);

  template <typename K, typename V, typename D, typename A>
  static std::string ToString(const std::map<K, V, D, A> &map_data);

  template <typename K, typename V, typename D, typename A>
  static std::string ToString(const std::multimap<K, V, D, A> &multimap_data);

  template <typename F, typename S>
  static std::string ToString(const std::pair<F, S> &pair_data);

  template <typename InputIter>
  static std::string ToString(InputIter first, InputIter last,
                              const std::string &separator = "|");

  static std::string BinaryToString(const void *buf, size_t len, const std::string &separator = "",
                                    size_t lines = 0);

  static std::string BinaryToString(const std::string &binary_data, const std::string &separator = "",
                                    size_t lines = 0);

  static int StringToBinary(const char *ascii_data, unsigned char *binary_data,
                            int binary_size);

  static std::string StringToBinary(const std::string &binary_data, const std::string &separator = "",
                                    size_t lines = 0);

  static std::string Replace(const std::string &str, const std::string &src,
                             const std::string &dest);

  static std::string Replace(const std::string &str,
                             const std::map<std::string, std::string> &replacements);

  static bool MatchPeriod(const std::string &str, const std::string &pattern);

  static bool MatchPeriod(const std::string &str, const std::vector<std::string> &patterns);

  static bool IsPrimeNumber(size_t n);

  static void Daemon();

  static void IgnorePipe();

  static char HexToChar(const std::string &hex_str);

  static size_t ToSize(const std::string &str, size_t default_size);

  // ---- Backward-compatibility aliases (legacy lower_case API) ----
  static std::string trim(const std::string &s,
                          const std::string &chars = " \r\n\t",
                          bool is_char = true) { return Trim(s, chars, is_char); }
  static std::string trimleft(const std::string &s,
                              const std::string &chars = " \r\n\t",
                              bool is_char = true) { return TrimLeft(s, chars, is_char); }
  static std::string trimright(const std::string &s,
                               const std::string &chars = " \r\n\t",
                               bool is_char = true) { return TrimRight(s, chars, is_char); }
  static std::string upper(const std::string &s) { return ToUpper(s); }
  static std::string lower(const std::string &s) { return ToLower(s); }
  static bool isPrimeNumber(size_t n) { return IsPrimeNumber(n); }
  static bool matchPeriod(const std::string &s, const std::string &p) { return MatchPeriod(s, p); }
  static bool matchPeriod(const std::string &s, const std::vector<std::string> &p) {
    return MatchPeriod(s, p);
  }
  static std::string replace(const std::string &s, const std::string &src,
                             const std::string &dest) { return Replace(s, src, dest); }
  static std::string replace(const std::string &s,
                             const std::map<std::string, std::string> &r) {
    return Replace(s, r);
  }
  template <typename T>
  static std::vector<T> sepstr(const std::string &s, const std::string &sep,
                               bool with_empty = false) {
    return SeparateString<T>(s, sep, with_empty);
  }
  template <typename T>
  static T strto(const std::string &s) { return StringTo<T>(s); }
  template <typename T>
  static T strto(const std::string &s, const std::string &d) {
    return StringTo<T>(s, d);
  }
  template <typename T>
  static std::string tostr(const T &v) { return ToString(v); }
  template <typename T>
  static std::string Tostr(const T &v) { return ToString(v); }
  static int str2tm(const std::string &s, const std::string &fmt, struct tm &t) {
    return StringToTm(s, fmt, t);
  }
  static int strgmt2tm(const std::string &s, struct tm &t) { return StringGmtToTm(s, t); }
  static std::string tm2str(const struct tm &t,
                            const std::string &fmt = "%Y%m%d%H%M%S") { return TmToString(t, fmt); }
  static std::string tm2str(const time_t &t,
                            const std::string &fmt = "%Y%m%d%H%M%S") { return TmToString(t, fmt); }
  static std::string now2str(const std::string &fmt = "%Y%m%d%H%M%S") { return NowToString(fmt); }
  static std::string tm2GMTstr(const struct tm &t) { return TmToGmtString(t); }
  static std::string tm2GMTstr(const time_t &t) { return TmToGmtString(t); }
  static std::string nowdate2str() { return NowDateToString(); }
  static std::string nowtime2str() { return NowTimeToString(); }
  static int64_t now2ms() { return NowToMilliseconds(); }
  static int64_t now2us() { return NowToMicroseconds(); }
  static std::string bin2str(const void *buf, size_t len,
                             const std::string &sep = "", size_t lines = 0) {
    return BinaryToString(buf, len, sep, lines);
  }
  static std::string bin2str(const std::string &s, const std::string &sep = "",
                             size_t lines = 0) { return BinaryToString(s, sep, lines); }
  static int str2bin(const char *ascii, unsigned char *bin, int sz) {
    return StringToBinary(ascii, bin, sz);
  }
  static char x2c(const std::string &hex) { return HexToChar(hex); }
  static size_t toSize(const std::string &s, size_t def) { return ToSize(s, def); }
  static void daemon() { Daemon(); }
  static void ignorePipe() { IgnorePipe(); }
};

namespace internal {
template <typename T>
struct StringToNumeric {
  T operator()(const std::string &str) {
    std::string s = "0";

    if (!str.empty()) {
      s = str;
    }

    std::istringstream buffer(s);

    T value;
    buffer >> value;

    return value;
  }
};

template <>
struct StringToNumeric<char> {
  char operator()(const std::string &str) {
    if (!str.empty()) {
      return str[0];
    }
    return 0;
  }
};

template <>
struct StringToNumeric<short> {
  short operator()(const std::string &str) {
    if (!str.empty()) {
      return static_cast<short>(std::stoi(str));
    }
    return 0;
  }
};

template <>
struct StringToNumeric<unsigned short> {
  unsigned short operator()(const std::string &str) {
    if (!str.empty()) {
      return static_cast<unsigned short>(std::stoul(str, nullptr, 10));
    }
    return 0;
  }
};

template <>
struct StringToNumeric<int> {
  int operator()(const std::string &str) {
    if (!str.empty()) {
      return std::stoi(str);
    }
    return 0;
  }
};

template <>
struct StringToNumeric<unsigned int> {
  unsigned int operator()(const std::string &str) {
    if (!str.empty()) {
      return static_cast<unsigned int>(std::stoul(str, nullptr, 10));
    }
    return 0;
  }
};

template <>
struct StringToNumeric<long> {
  long operator()(const std::string &str) {
    if (!str.empty()) {
      return std::stol(str);
    }
    return 0;
  }
};

template <>
struct StringToNumeric<long long> {
  long long operator()(const std::string &str) {
    if (!str.empty()) {
      return std::stoll(str);
    }
    return 0;
  }
};

template <>
struct StringToNumeric<unsigned long> {
  unsigned long operator()(const std::string &str) {
    if (!str.empty()) {
      return std::stoul(str, nullptr, 10);
    }
    return 0;
  }
};

template <>
struct StringToNumeric<float> {
  float operator()(const std::string &str) {
    if (!str.empty()) {
      return std::stof(str);
    }
    return 0.0f;
  }
};

template <>
struct StringToNumeric<double> {
  double operator()(const std::string &str) {
    if (!str.empty()) {
      return std::stod(str);
    }
    return 0.0;
  }
};

template <typename T>
struct StringToGeneric {
  T operator()(const std::string &str) {
    std::istringstream buffer(str);

    T value;
    buffer >> value;

    return value;
  }
};

template <>
struct StringToGeneric<std::string> {
  std::string operator()(const std::string &str) { return str; }
};

} // namespace internal

template <typename T>
T Common::StringTo(const std::string &str) {
  typedef typename TL::TypeSelect<TL::TypeTraits<T>::isStdArith,
                                  internal::StringToNumeric<T>,
                                  internal::StringToGeneric<T>>::Result string_to_type;

  return string_to_type()(str);
}

template <typename T>
T Common::StringTo(const std::string &str, const std::string &default_value) {
  std::string s;

  if (!str.empty()) {
    s = str;
  } else {
    s = default_value;
  }

  return StringTo<T>(s);
}

template <typename T>
std::vector<T> Common::SeparateString(const std::string &str, const std::string &separator,
                                      bool with_empty) {
  std::vector<T> result;

  std::string::size_type pos = 0;
  std::string::size_type pos1 = 0;

  while (true) {
    std::string s;
    pos1 = str.find_first_of(separator, pos);
    if (pos1 == std::string::npos) {
      if (pos + 1 <= str.length()) {
        s = str.substr(pos);
      }
    } else if (pos1 == pos) {
      s = "";
    } else {
      s = str.substr(pos, pos1 - pos);
      pos = pos1;
    }

    if (with_empty) {
      result.push_back(StringTo<T>(s));
    } else {
      if (!s.empty()) {
        T tmp = StringTo<T>(s);
        result.push_back(tmp);
      }
    }

    if (pos1 == std::string::npos) {
      break;
    }

    pos++;
  }

  return result;
}
template <typename T>
std::string Common::ToString(const T &value) {
  std::ostringstream buffer;
  buffer << value;
  return buffer.str();
}

template <typename T>
std::string Common::ToString(const std::vector<T> &vec) {
  std::string result;
  for (size_t i = 0; i < vec.size(); i++) {
    result += ToString(vec[i]);
    result += " ";
  }
  return result;
}

template <typename K, typename V, typename D, typename A>
std::string Common::ToString(const std::map<K, V, D, A> &map_data) {
  std::string buffer;
  auto it = map_data.begin();
  while (it != map_data.end()) {
    buffer += " [";
    buffer += ToString(it->first);
    buffer += "]=[";
    buffer += ToString(it->second);
    buffer += "] ";
    ++it;
  }
  return buffer;
}

template <typename K, typename V, typename D, typename A>
std::string Common::ToString(const std::multimap<K, V, D, A> &multimap_data) {
  std::string buffer;
  auto it = multimap_data.begin();
  while (it != multimap_data.end()) {
    buffer += " [";
    buffer += ToString(it->first);
    buffer += "]=[";
    buffer += ToString(it->second);
    buffer += "] ";
    ++it;
  }
  return buffer;
}

template <typename F, typename S>
std::string Common::ToString(const std::pair<F, S> &pair_data) {
  std::string buffer;
  buffer += "[";
  buffer += ToString(pair_data.first);
  buffer += "]=[";
  buffer += ToString(pair_data.second);
  buffer += "]";
  return buffer;
}

template <typename InputIter>
std::string Common::ToString(InputIter first, InputIter last, const std::string &separator) {
  std::string buffer;
  auto it = first;

  while (it != last) {
    buffer += ToString(*it);
    ++it;

    if (it != last) {
      buffer += separator;
    } else {
      break;
    }
  }

  return buffer;
}

} // namespace tinylib
#endif // TINYLIB_COMMON_H_
