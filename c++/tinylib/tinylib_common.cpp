// Copyright (c) 2025 tinylib
//
// tc_common.cpp - Common utility functions implementation

#include "tinylib_common.h"
#include <cmath>
#include <csignal>
#include <cstring>
#include <sys/time.h>

namespace tinylib {

std::string Common::Trim(const std::string& str, const std::string& chars,
                         bool is_char) {
  if (str.empty()) {
    return str;
  }

  if (!is_char) {
    return TrimRight(TrimLeft(str, chars, false), chars, false);
  }

  return TrimRight(TrimLeft(str, chars, true), chars, true);
}

std::string Common::TrimLeft(const std::string& str, const std::string& chars,
                             bool is_char) {
  if (str.empty()) {
    return str;
  }

  if (!is_char) {
    if (str.length() < chars.length()) {
      return str;
    }

    if (str.compare(0, chars.length(), chars) == 0) {
      return str.substr(chars.length());
    }

    return str;
  }

  std::string::size_type pos = 0;
  while (pos < str.length()) {
    if (chars.find_first_of(str[pos]) == std::string::npos) {
      break;
    }
    pos++;
  }

  if (pos == 0) {
    return str;
  }

  return str.substr(pos);
}

std::string Common::TrimRight(const std::string& str, const std::string& chars,
                              bool is_char) {
  if (str.empty()) {
    return str;
  }

  if (!is_char) {
    if (str.length() < chars.length()) {
      return str;
    }

    if (str.compare(str.length() - chars.length(), chars.length(), chars) == 0) {
      return str.substr(0, str.length() - chars.length());
    }

    return str;
  }

  std::string::size_type pos = str.length();
  while (pos != 0) {
    if (chars.find_first_of(str[pos - 1]) == std::string::npos) {
      break;
    }
    pos--;
  }

  if (pos == str.length()) {
    return str;
  }

  return str.substr(0, pos);
}

std::string Common::ToLower(const std::string& str) {
  std::string result = str;
  for (auto& c : result) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return result;
}

std::string Common::ToUpper(const std::string& str) {
  std::string result = str;
  for (auto& c : result) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return result;
}

bool Common::IsDigit(const std::string& input) {
  if (input.empty()) {
    return false;
  }

  for (const auto& c : input) {
    if (!std::isdigit(static_cast<unsigned char>(c))) {
      return false;
    }
  }
  return true;
}

int Common::StringToTm(const std::string& str, const std::string& format,
                       struct tm& time_tm) {
  char* p = strptime(str.c_str(), format.c_str(), &time_tm);
  return (p != nullptr) ? 0 : -1;
}

int Common::StringGmtToTm(const std::string& str, struct tm& time_tm) {
  return StringToTm(str, "%a, %d %b %Y %H:%M:%S GMT", time_tm);
}

std::string Common::TmToString(const struct tm& time_tm,
                               const std::string& format) {
  char time_string[255] = "\0";
  strftime(time_string, sizeof(time_string), format.c_str(), &time_tm);
  return std::string(time_string);
}

std::string Common::TmToString(const time_t& t, const std::string& format) {
  struct tm tt;
  localtime_r(&t, &tt);
  return TmToString(tt, format);
}

std::string Common::NowToString(const std::string& format) {
  time_t t = time(nullptr);
  return TmToString(t, format.c_str());
}

std::string Common::NowToGmtString() {
  time_t t = time(nullptr);
  return TmToGmtString(t);
}

std::string Common::TmToGmtString(const time_t& t) {
  struct tm tt;
  gmtime_r(&t, &tt);
  return TmToString(tt, "%a, %d %b %Y %H:%M:%S GMT");
}

std::string Common::TmToGmtString(const struct tm& time_tm) {
  return TmToString(time_tm, "%a, %d %b %Y %H:%M:%S GMT");
}

std::string Common::NowDateToString() {
  return NowToString("%Y%m%d");
}

std::string Common::NowTimeToString() {
  return NowToString("%H%M%S");
}

int64_t Common::NowToMilliseconds() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  return tv.tv_sec * static_cast<int64_t>(1000) + tv.tv_usec / 1000;
}

int64_t Common::NowToMicroseconds() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  return tv.tv_sec * static_cast<int64_t>(1000000) + tv.tv_usec;
}

// Lookup table for binary to hex string conversion
static const char kBinaryToHexTable[256][4] = {
    "00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "0a", "0b",
    "0c", "0d", "0e", "0f", "10", "11", "12", "13", "14", "15", "16", "17",
    "18", "19", "1a", "1b", "1c", "1d", "1e", "1f", "20", "21", "22", "23",
    "24", "25", "26", "27", "28", "29", "2a", "2b", "2c", "2d", "2e", "2f",
    "30", "31", "32", "33", "34", "35", "36", "37", "38", "39", "3a", "3b",
    "3c", "3d", "3e", "3f", "40", "41", "42", "43", "44", "45", "46", "47",
    "48", "49", "4a", "4b", "4c", "4d", "4e", "4f", "50", "51", "52", "53",
    "54", "55", "56", "57", "58", "59", "5a", "5b", "5c", "5d", "5e", "5f",
    "60", "61", "62", "63", "64", "65", "66", "67", "68", "69", "6a", "6b",
    "6c", "6d", "6e", "6f", "70", "71", "72", "73", "74", "75", "76", "77",
    "78", "79", "7a", "7b", "7c", "7d", "7e", "7f", "80", "81", "82", "83",
    "84", "85", "86", "87", "88", "89", "8a", "8b", "8c", "8d", "8e", "8f",
    "90", "91", "92", "93", "94", "95", "96", "97", "98", "99", "9a", "9b",
    "9c", "9d", "9e", "9f", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7",
    "a8", "a9", "aa", "ab", "ac", "ad", "ae", "af", "b0", "b1", "b2", "b3",
    "b4", "b5", "b6", "b7", "b8", "b9", "ba", "bb", "bc", "bd", "be", "bf",
    "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "ca", "cb",
    "cc", "cd", "ce", "cf", "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7",
    "d8", "d9", "da", "db", "dc", "dd", "de", "df", "e0", "e1", "e2", "e3",
    "e4", "e5", "e6", "e7", "e8", "e9", "ea", "eb", "ec", "ed", "ee", "ef",
    "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "fa", "fb",
    "fc", "fd", "fe", "ff"};

std::string Common::BinaryToString(const void* buf, size_t len,
                                   const std::string& separator, size_t lines) {
  if (buf == nullptr || len <= 0) {
    return "";
  }

  std::string out;
  const auto* p = static_cast<const unsigned char*>(buf);

  for (size_t i = 0; i < len; ++i, ++p) {
    out += kBinaryToHexTable[*p][0];
    out += kBinaryToHexTable[*p][1];
    out += separator;

    if ((lines != 0) && ((i + 1) % lines == 0)) {
      out += "\n";
    }
  }

  return out;
}

std::string Common::BinaryToString(const std::string& binary_data,
                                   const std::string& separator, size_t lines) {
  return BinaryToString(binary_data.data(), binary_data.length(), separator,
                        lines);
}

int Common::StringToBinary(const char* ascii_data, unsigned char* binary_data,
                           int binary_size) {
  int ascii_length = std::strlen(ascii_data);

  int real_length =
      (ascii_length / 2 > binary_size) ? binary_size : (ascii_length / 2);
  for (int i = 0; i < real_length; i++) {
    binary_data[i] = HexToChar(std::string(ascii_data + i * 2, 2));
  }
  return real_length;
}

std::string Common::StringToBinary(const std::string& binary_data,
                                   const std::string& separator, size_t lines) {
  const char* ascii_data = binary_data.c_str();
  int ascii_length = static_cast<int>(binary_data.length());
  std::string result;

  for (int i = 0; i < ascii_length; i++) {
    result += HexToChar(std::string(ascii_data + i, 2));
    i++;
    i += static_cast<int>(separator.length());

    if (lines != 0 && result.length() % lines == 0) {
      i++;
    }
  }

  return result;
}

char Common::HexToChar(const std::string& hex_str) {
  if (hex_str.length() < 2) {
    return '\0';
  }

  char digit;
  digit = (hex_str[0] >= 'A' ? ((hex_str[0] & 0xdf) - 'A') + 10
                             : (hex_str[0] - '0'));
  digit *= 16;
  digit += (hex_str[1] >= 'A' ? ((hex_str[1] & 0xdf) - 'A') + 10
                              : (hex_str[1] - '0'));

  return digit;
}

std::string Common::Replace(const std::string& str, const std::string& src,
                            const std::string& dest) {
  if (src.empty()) {
    return str;
  }

  std::string buf = str;
  std::string::size_type pos = 0;

  while ((pos = buf.find(src, pos)) != std::string::npos) {
    buf.replace(pos, src.length(), dest);
    pos += dest.length();
  }

  return buf;
}

std::string Common::Replace(
    const std::string& str,
    const std::map<std::string, std::string>& replacements) {
  if (str.empty()) {
    return str;
  }

  std::string tmp = str;
  for (const auto& pair : replacements) {
    std::string::size_type pos = 0;
    while ((pos = tmp.find(pair.first, pos)) != std::string::npos) {
      tmp.replace(pos, pair.first.length(), pair.second);
      pos += pair.second.length();
    }
  }

  return tmp;
}

bool Common::MatchPeriod(const std::string& str, const std::string& pattern) {
  if (str.empty()) {
    return false;
  }

  if (pattern.empty()) {
    return true;
  }

  if (pattern.find('*') == std::string::npos) {
    return str == pattern;
  }

  std::string::size_type s_index = 0;
  std::string::size_type pat_index = 0;

  do {
    if (pattern[pat_index] == '*') {
      if (str[s_index] == '.') {
        return false;
      }

      while (s_index < str.size() && str[s_index] != '.') {
        ++s_index;
      }
      pat_index++;
    } else {
      if (pattern[pat_index] != str[s_index]) {
        return false;
      }
      ++s_index;
      ++pat_index;
    }
  } while (s_index < str.size() && pat_index < pattern.size());

  return s_index == str.size() && pat_index == pattern.size();
}

bool Common::MatchPeriod(const std::string& str,
                         const std::vector<std::string>& patterns) {
  for (const auto& pattern : patterns) {
    if (Common::MatchPeriod(str, pattern)) {
      return true;
    }
  }
  return false;
}

void Common::Daemon() {
  pid_t pid;

  if ((pid = fork()) != 0) {
    exit(0);
  }

  setsid();

  signal(SIGINT, SIG_IGN);
  signal(SIGHUP, SIG_IGN);
  signal(SIGQUIT, SIG_IGN);
  signal(SIGPIPE, SIG_IGN);
  signal(SIGTTOU, SIG_IGN);
  signal(SIGTTIN, SIG_IGN);
  signal(SIGCHLD, SIG_IGN);
  signal(SIGTERM, SIG_IGN);
  IgnorePipe();

  if ((pid = fork()) != 0) {
    exit(0);
  }

  umask(0);
}

void Common::IgnorePipe() {
  struct sigaction sig;

  sig.sa_handler = SIG_IGN;
  sig.sa_flags = 0;
  sigemptyset(&sig.sa_mask);
  sigaction(SIGPIPE, &sig, nullptr);
}

bool Common::IsPrimeNumber(size_t n) {
  size_t nn = static_cast<size_t>(std::sqrt(static_cast<double>(n)));
  for (size_t i = 2; i < nn; i++) {
    if (n % i == 0) {
      return false;
    }
  }
  return true;
}

size_t Common::ToSize(const std::string& str, size_t default_size) {
  if (str.empty()) {
    return default_size;
  }

  char c = str[str.length() - 1];
  if (c != 'K' && c != 'M' && c != 'G' &&
      Common::Trim(str) == Common::ToString(Common::StringTo<size_t>(str))) {
    return Common::StringTo<size_t>(str);
  } else if (c == 'K' || c == 'M' || c == 'G') {
    if (str.length() == 1) {
      return default_size;
    }

    float n = Common::StringTo<float>(str.substr(0, str.length() - 1));

    if (Common::Trim(str.substr(0, str.length() - 1)) != Common::ToString(n)) {
      return default_size;
    }

    if (c == 'K') {
      return static_cast<size_t>(n * 1024);
    }
    if (c == 'M') {
      return static_cast<size_t>(n * 1024 * 1024);
    }
    if (c == 'G') {
      return static_cast<size_t>(n * 1024 * 1024 * 1024);
    }
  }

  return default_size;
}

}  // namespace tinylib
