#include "tinylib_parsepara.h"

namespace tinylib {

// 需要编码的特殊字符表
const char kEncodeTable[] = "=&%\r\n";

ParseParam::ParseParam(const std::string& param) { 
  Load(param); 
}

ParseParam::ParseParam(const std::map<std::string, std::string>& param_map) { 
  Load(param_map); 
}

ParseParam::ParseParam(const ParseParam& other) : param_map_(other.param_map_) {}

ParseParam& ParseParam::operator=(const ParseParam& other) {
  if (this != &other) {
    Clear();
    param_map_ = other.param_map_;
  }
  return *this;
}

bool ParseParam::operator==(const ParseParam& other) const {
  return param_map_ == other.param_map_;
}

ParseParam ParseParam::operator+(const ParseParam& other) const {
  std::map<std::string, std::string> merged_map = param_map_;
  merged_map.insert(other.param_map_.begin(), other.param_map_.end());
  return ParseParam(merged_map);
}

ParseParam& ParseParam::operator+=(const ParseParam& other) {
  param_map_.insert(other.param_map_.begin(), other.param_map_.end());
  return *this;
}

void ParseParam::Clear() { 
  param_map_.clear(); 
}

std::string ParseParam::EncodeMap(const std::map<std::string, std::string>& param_map) const {
  std::string result;
  
  auto it = param_map.begin();
  while (it != param_map.end()) {
    result += EncodeString(it->first) + "=" + EncodeString(it->second);
    ++it;
    if (it != param_map.end()) {
      result += "&";
    }
  }
  
  return result;
}

void ParseParam::DecodeMap(const std::string& param, 
                           std::map<std::string, std::string>& param_map) const {
  bool found_equal = false;
  const char kEqual = '=';
  const char kAmpersand = '&';
  std::string name;
  std::string value;
  std::string buffer;

  if (param.empty()) {
    param_map.clear();
    return;
  }

  for (size_t pos = 0; pos <= param.length(); ++pos) {
    if (pos < param.length() && param[pos] == kEqual) {
      // 遇到等号，前面的是参数名
      name = DecodeString(buffer);
      buffer.clear();
      found_equal = true;
    } else if (pos == param.length() || param[pos] == kAmpersand) {
      // 遇到&或字符串结束，前面的是参数值
      value = DecodeString(buffer);
      buffer.clear();
      
      if (!name.empty() && found_equal) {
        param_map[name] = value;
        found_equal = false;
      }
    } else {
      buffer += param[pos];
    }
  }
}

void ParseParam::Load(const std::string& param) {
  Clear();
  DecodeMap(param, param_map_);
}

void ParseParam::Load(const std::map<std::string, std::string>& param_map) { 
  param_map_ = param_map; 
}

std::string ParseParam::ToString() const { 
  return EncodeMap(param_map_); 
}

std::string& ParseParam::operator[](const std::string& name) { 
  return param_map_[name]; 
}

std::string ParseParam::GetValue(const std::string& name) const {
  auto it = param_map_.find(name);
  return (it != param_map_.end()) ? it->second : std::string();
}

void ParseParam::SetValue(const std::string& name, const std::string& value) {
  param_map_[name] = value;
}

std::map<std::string, std::string>& ParseParam::ToMap() { 
  return param_map_; 
}

const std::map<std::string, std::string>& ParseParam::ToMap() const { 
  return param_map_; 
}

void ParseParam::Traverse(TraverseFunc func, void* user_data) {
  for (const auto& pair : param_map_) {
    func(pair.first, pair.second, user_data);
  }
}

char ParseParam::HexToChar(const std::string& hex_str) {
  if (hex_str.length() < 2) {
    return '\0';
  }

  char digit = (hex_str[0] >= 'A' ? ((hex_str[0] & 0xdf) - 'A') + 10 : (hex_str[0] - '0'));
  digit *= 16;
  digit += (hex_str[1] >= 'A' ? ((hex_str[1] & 0xdf) - 'A') + 10 : (hex_str[1] - '0'));

  return digit;
}

std::string ParseParam::DecodeString(const std::string& param) {
  std::string result;
  
  for (size_t pos = 0; pos < param.length(); ++pos) {
    if (param[pos] == '%') {
      if (pos >= param.length() - 2) {
        break;
      }
      result += HexToChar(param.substr(pos + 1, 2));
      pos += 2;  // 跳过接下来的两个字符
    } else {
      result += param[pos];
    }
  }
  
  return result;
}

std::string ParseParam::EncodeString(const std::string& param) {
  std::string result;
  static const char kHexTable[] = "0123456789ABCDEF";
  
  for (char ch : param) {
    if (std::string(kEncodeTable).find(ch) != std::string::npos) {
      result += '%';
      result += kHexTable[(ch >> 4) & 0x0f];
      result += kHexTable[ch & 0x0f];
    } else {
      result += ch;
    }
  }
  
  return result;
}

} // namespace tinylib
