// Copyright (c) 2025 tinylib
//
// tc_cgi.cpp - CGI parameter parsing implementation
//
// Platform notes:
//   - ParseCgi() reads environment via getenv() — works on Linux and macOS.
//     The legacy `environ` global is Linux-friendly but non-portable;
//     we replace it with POSIX getenv() for the well-known CGI variables.

#include "tinylib_cgi.h"
#include "tinylib_common.h"
#include "tinylib_http.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>

namespace tinylib {

using std::endl;
using std::map;
using std::string;
using std::vector;

// ---- CgiUpload -----------------------------------------------------------------

std::ostream& operator<<(std::ostream& os, const CgiUpload& u) {
  os << u.ToString();
  return os;
}

CgiUpload::CgiUpload(const CgiUpload& other) = default;
CgiUpload& CgiUpload::operator=(const CgiUpload& other) = default;

std::string CgiUpload::ToString() const {
  std::string buf;
  buf += "[file_name:" + file_name_ + "]";
  buf += " [real_file_name:" + real_file_name_ + "]";
  buf += " [server_file_name:" + server_file_name_ + "]";
  buf += " [size:" + Common::ToString(size_) + "]";
  buf += " [over_size:" + Common::ToString(over_size_) + "]";
  return buf;
}

// ---- CGI well-known environment variable names ---------------------------------

namespace {

// Map EnvType enum → CGI environment variable name (POSIX standard).
const char* EnvName(int env) {
  switch (env) {
    case Cgi::kServerSoftware:   return "SERVER_SOFTWARE";
    case Cgi::kServerName:       return "SERVER_NAME";
    case Cgi::kGatewayInterface: return "GATEWAY_INTERFACE";
    case Cgi::kServerProtocol:   return "SERVER_PROTOCOL";
    case Cgi::kServerPort:       return "SERVER_PORT";
    case Cgi::kRequestMethod:    return "REQUEST_METHOD";
    case Cgi::kPathInfo:         return "PATH_INFO";
    case Cgi::kPathTranslated:   return "PATH_TRANSLATED";
    case Cgi::kScriptName:       return "SCRIPT_NAME";
    case Cgi::kHttpCookie:       return "HTTP_COOKIE";
    case Cgi::kQueryString:      return "QUERY_STRING";
    case Cgi::kRemoteHost:       return "REMOTE_HOST";
    case Cgi::kRemoteAddr:       return "REMOTE_ADDR";
    case Cgi::kAuthType:         return "AUTH_TYPE";
    case Cgi::kRemoteUser:       return "REMOTE_USER";
    case Cgi::kRemoteIdent:      return "REMOTE_IDENT";
    case Cgi::kContentType:      return "CONTENT_TYPE";
    case Cgi::kContentLength:    return "CONTENT_LENGTH";
    case Cgi::kHttpUserAgent:    return "HTTP_USER_AGENT";
    default:                     return nullptr;
  }
}

// All CGI well-known variable names (used to populate env_ map portably).
const char* const kCgiEnvNames[] = {
    "SERVER_SOFTWARE", "SERVER_NAME", "GATEWAY_INTERFACE",
    "SERVER_PROTOCOL", "SERVER_PORT", "REQUEST_METHOD",
    "PATH_INFO",       "PATH_TRANSLATED", "SCRIPT_NAME",
    "HTTP_COOKIE",     "QUERY_STRING",   "REMOTE_HOST",
    "REMOTE_ADDR",     "AUTH_TYPE",       "REMOTE_USER",
    "REMOTE_IDENT",    "CONTENT_TYPE",    "CONTENT_LENGTH",
    "HTTP_USER_AGENT", nullptr};

}  // namespace

// ---- Cgi -----------------------------------------------------------------------

Cgi::Cgi()
    : is_(nullptr),
      max_upload_files_(1),
      upload_max_size_(20 * 1024 * 1024),
      over_upload_files_(false),
      max_content_length_(20 * 1024 * 1024),
      upload_file_over_size_(false) {}

Cgi::~Cgi() = default;

Cgi& Cgi::operator=(const Cgi&) {
  // Cgi is intentionally non-copyable (istringstream member).
  // This operator exists only for the legacy interface and should not be called.
  return *this;
}

void Cgi::SetUpload(const std::string& prefix, int max_files,
                    size_t max_size, size_t max_content) {
  upload_file_prefix_  = prefix;
  max_upload_files_    = max_files;
  upload_max_size_     = max_size;
  max_content_length_  = max_content;
}

void Cgi::ParseCgi() {
  // Portable: use getenv() for each well-known CGI variable name.
  for (int i = 0; kCgiEnvNames[i] != nullptr; ++i) {
    const char* val = getenv(kCgiEnvNames[i]);
    if (val != nullptr) {
      env_[kCgiEnvNames[i]] = val;
    }
  }
  is_ = &std::cin;
  ReadCgiInput(params_, cookies_);
}

void Cgi::ParseCgi(const HttpRequest& request) {
  SetCgiEnv("QUERY_STRING",   request.GetRequestParam());
  SetCgiEnv("CONTENT_LENGTH", Common::Tostr(request.GetContentLength()));
  SetCgiEnv("HTTP_COOKIE",    request.GetHeader("Cookie"));
  SetCgiEnv("CONTENT_TYPE",   request.GetHeader("Content-Type"));
  SetCgiEnv("REQUEST_METHOD", request.IsGET() ? "GET" : "POST");

  buffer_ = request.GetContent();
  iss_.str(buffer_);
  is_ = &iss_;

  ReadCgiInput(params_, cookies_);
}

void Cgi::GetPOST(std::string& buffer) {
  size_t size = static_cast<size_t>(
      atol(GetCgiEnv(Cgi::kContentLength).c_str()));

  if (size > max_content_length_) {
    throw CgiException("[Cgi::GetPOST] CONTENT_LENGTH is too large");
  }
  if (size == 0) return;

  buffer = buffer_;
  if (buffer.size() < size) {
    throw CgiException("[Cgi::GetPOST] content size " +
                       Common::ToString(buffer.size()) + " < " +
                       Common::ToString(size));
  }
}

void Cgi::GetGET(std::string& buffer) {
  buffer = GetCgiEnv(Cgi::kQueryString);
}

void Cgi::ReadCgiInput(std::multimap<std::string, std::string>& params,
                       std::map<std::string, std::string>& cookies) {
  std::string cookie_str = GetCgiEnv(Cgi::kHttpCookie);
  ParseCookies(cookies, cookie_str);

  std::string method = GetCgiEnv(kRequestMethod);
  std::string buf;

  if (method.find("POST") != std::string::npos) {
    std::string ct = GetCgiEnv(kContentType);
    if (ct.find("multipart/form-data") != std::string::npos) {
      ParseUpload(params);
    } else if (ct.find("application/x-www-form-urlencoded") !=
               std::string::npos) {
      GetPOST(buf);
      ParseNormal(params, buf);
    }
    GetGET(buf);
  } else {
    // GET or default
    GetGET(buf);
  }

  if (!buf.empty()) {
    ParseNormal(params, buf);
  }
}

void Cgi::ParseNormal(std::multimap<std::string, std::string>& params,
                      const std::string& buf) {
  int flag = 0;  // 0=reading name, 1=reading value
  std::string name, value, token;
  size_t len = buf.size();
  size_t pos = 0;

  while (pos < len) {
    token.clear();
    if (flag == 0) {
      while (pos < len && buf[pos] != '=') {
        token += (buf[pos] == '+') ? ' ' : buf[pos];
        ++pos;
      }
    } else {
      while (pos < len && buf[pos] != '&') {
        token += (buf[pos] == '+') ? ' ' : buf[pos];
        ++pos;
      }
    }

    if (flag == 0) {
      name = DecodeURL(token);
      if (pos >= len || buf[pos] != '=') {
        params.insert({name, ""});
      } else {
        flag = 1;
      }
    } else {
      value = DecodeURL(token);
      params.insert({name, value});
      flag = 0;
    }
    ++pos;
  }
}

void Cgi::ParseCookies(std::map<std::string, std::string>& cookies,
                       const std::string& buf) {
  if (buf.empty()) return;

  size_t len = buf.size();
  size_t pos = 0;
  std::string name, value;
  int flag = 1;  // 1=name, 0=value

  while (pos < len) {
    char c = buf[pos];
    if (c == '=') {
      if (pos == len - 1) {
        name = DecodeURL(Common::TrimLeft(name, " "));
        cookies[name] = DecodeURL(value);
        name.clear();
        value.clear();
      }
      flag = 0;
    } else if (c == ';' || pos == len - 1) {
      if (flag == 0) {
        if (pos == len - 1) value += c;
        name = DecodeURL(Common::TrimLeft(name, " "));
        cookies[name] = DecodeURL(value);
        name.clear();
        value.clear();
        flag = 1;
      }
    } else if (flag) {
      name += c;
    } else {
      value += c;
    }
    ++pos;
  }
}

void Cgi::IgnoreLine() {
  std::string line;
  while (true) {
    if (!std::getline(*is_, line)) {
      throw CgiException("[Cgi::IgnoreLine] unexpected end of stream");
    }
    line = Common::Trim(line, "\r\n");
    if (line.empty()) break;
  }
}

bool Cgi::WriteFile(FILE* fp, const std::string& file_key,
                    const std::string& data, size_t& total_written) {
  if (fp == nullptr) return false;

  auto it = upload_files_.find(file_key);
  if (it == upload_files_.end()) return false;
  CgiUpload& info = it->second;

  if (info.over_size_ || total_written > upload_max_size_ ||
      total_written + data.size() > upload_max_size_) {
    info.over_size_      = true;
    upload_file_over_size_ = true;
    return false;
  }

  size_t n = fwrite(data.c_str(), 1, data.size(), fp);
  if (n != data.size()) {
    fclose(fp);
    throw CgiException("[Cgi::WriteFile] write error: " +
                       info.server_file_name_ + ": " + strerror(errno));
  }
  total_written  += data.size();
  info.size_      = total_written;
  return true;
}

void Cgi::ParseFormData(std::multimap<std::string, std::string>& params,
                        const std::string& boundary) {
  std::string line;
  if (!std::getline(*is_, line)) {
    throw CgiException("[Cgi::ParseFormData] unexpected end of stream");
  }

  // Parse: Content-Disposition: form-data; name="NAME"[; filename="FILE"]
  static const std::string kNamePrefix = "Content-Disposition: form-data; name=\"";
  std::string::size_type p1 = kNamePrefix.size();
  std::string::size_type p2 = line.find('"', p1);
  if (p2 == std::string::npos) {
    throw CgiException("[Cgi::ParseFormData] bad Content-Disposition");
  }
  std::string name = line.substr(p1, p2 - p1);

  std::string::size_type fn_pos = line.find("filename=\"");
  if (fn_pos != std::string::npos) {
    // --- File upload field ---
    fn_pos += 10;  // skip 'filename="'
    p2 = line.find('"', fn_pos);
    if (p2 == std::string::npos) {
      throw CgiException("[Cgi::ParseFormData] bad filename in Content-Disposition");
    }
    std::string real_name = line.substr(fn_pos, p2 - fn_pos);

    FILE* fp = nullptr;
    std::string file_key;

    if (!real_name.empty()) {
      bool quota_ok = (max_upload_files_ < 0 ||
                       static_cast<int>(upload_files_.size()) < max_upload_files_);
      if (quota_ok) {
        params.insert({name, real_name});
        std::string server_name =
            upload_file_prefix_ + "_" + Common::ToString(upload_files_.size());

        CgiUpload info;
        info.file_name_        = name;
        info.real_file_name_   = real_name;
        info.server_file_name_ = server_name;
        upload_files_[name]    = info;
        file_key               = name;

        fp = fopen(server_name.c_str(), "w");
        if (fp == nullptr) {
          params.clear();
          throw CgiException("[Cgi::ParseFormData] cannot open upload file '" +
                             server_name + "': " + strerror(errno));
        }
      } else {
        over_upload_files_ = true;
      }
    }

    IgnoreLine();

    std::string last_buf;
    size_t total_written = 0;

    while (std::getline(*is_, line)) {
      std::string trimmed = Common::TrimRight(line);
      if (trimmed.find(boundary) != std::string::npos) {
        if (last_buf.size() < 2) {
          if (fp) fclose(fp);
          throw CgiException("[Cgi::ParseFormData] malformed multipart body");
        }
        last_buf.resize(last_buf.size() - 2);  // strip trailing \r\n
        WriteFile(fp, file_key, last_buf, total_written);
        if (fp) { fclose(fp); fp = nullptr; }

        if (trimmed == boundary) {
          ParseFormData(params, boundary);
        }
        return;
      }
      if (!last_buf.empty()) WriteFile(fp, file_key, last_buf, total_written);
      last_buf = line + "\n";
    }
    if (fp) fclose(fp);

  } else {
    // --- Regular text field ---
    IgnoreLine();
    std::string acc;
    while (std::getline(*is_, line)) {
      std::string trimmed = Common::TrimRight(line);
      if (trimmed.find(boundary) != std::string::npos) {
        if (acc.size() >= 2) acc.resize(acc.size() - 2);
        params.insert({name, acc});
        if (trimmed == boundary) ParseFormData(params, boundary);
        return;
      }
      acc += line + "\n";
    }
  }
}

void Cgi::ParseUpload(std::multimap<std::string, std::string>& params) {
  size_t size = static_cast<size_t>(
      atol(GetCgiEnv(Cgi::kContentLength).c_str()));
  if (size > max_content_length_) {
    throw CgiException("[Cgi::ParseUpload] CONTENT_LENGTH too large");
  }

  std::string ct = GetCgiEnv(Cgi::kContentType);
  std::string::size_type bpos = ct.find("boundary=");
  if (bpos == std::string::npos) return;

  std::string boundary = "--" + ct.substr(bpos + 9);
  std::string line;

  if (!std::getline(*is_, line)) {
    throw CgiException("[Cgi::ParseUpload] unexpected end of stream");
  }
  line = Common::Trim(line);
  if (line == boundary) {
    ParseFormData(params, boundary);
  } else {
    throw CgiException("[Cgi::ParseUpload] boundary mismatch");
  }
}

std::string& Cgi::operator[](const std::string& name) {
  auto it = params_.find(name);
  if (it != params_.end()) return it->second;
  return params_.insert({name, ""})->second;
}

std::string Cgi::GetValue(const std::string& name) const {
  auto it = params_.find(name);
  return (it != params_.end()) ? it->second : "";
}

const std::vector<std::string>& Cgi::GetMultiValue(
    const std::string& name, std::vector<std::string>& values) const {
  values.clear();
  auto range = params_.equal_range(name);
  for (auto it = range.first; it != range.second; ++it) {
    values.push_back(it->second);
  }
  return values;
}

const std::multimap<std::string, std::string>& Cgi::GetParamMap() const {
  return params_;
}

std::map<std::string, std::string> Cgi::GetParamMapEx() const {
  std::map<std::string, std::string> result;
  for (const auto& kv : params_) {
    result[kv.first] = kv.second;  // last value wins
  }
  return result;
}

const std::map<std::string, std::string>& Cgi::GetCookiesMap() const {
  return cookies_;
}

std::string Cgi::GetCookie(const std::string& name) const {
  auto it = cookies_.find(name);
  return (it != cookies_.end()) ? it->second : "";
}

std::string Cgi::SetCookie(const std::string& name, const std::string& value,
                            const std::string& expires,
                            const std::string& path,
                            const std::string& domain, bool secure) {
  if (name.empty()) return "";

  std::ostringstream os;
  os << "Set-Cookie: " << name << "=" << value << ";";
  if (!expires.empty()) os << " EXPIRES=" << expires << ";";
  if (!path.empty())    os << " PATH=" << path << ";";
  if (!domain.empty())  os << " DOMAIN=" << domain << ";";
  if (secure)           os << " SECURE";
  os << "\r\n";

  cookies_[name] = value;
  return os.str();
}

bool Cgi::IsParamEmpty() const { return params_.empty(); }

bool Cgi::IsParamExist(const std::string& name) const {
  return params_.find(name) != params_.end();
}

bool Cgi::IsUploadOverSize() const { return upload_file_over_size_; }

bool Cgi::IsUploadOverSize(std::vector<CgiUpload>& uploads) const {
  uploads.clear();
  for (const auto& kv : upload_files_) {
    if (kv.second.over_size_) uploads.push_back(kv.second);
  }
  return !uploads.empty();
}

const std::map<std::string, CgiUpload>& Cgi::GetUploadFilesMap() const {
  return upload_files_;
}

size_t Cgi::GetUploadFilesCount() const { return upload_files_.size(); }

std::string Cgi::GetCgiEnv(int env) {
  const char* name = EnvName(env);
  return (name != nullptr) ? GetCgiEnv(name) : "";
}

std::string Cgi::GetCgiEnv(const std::string& name) {
  auto it = env_.find(name);
  return (it != env_.end()) ? it->second : "";
}

void Cgi::SetCgiEnv(const std::string& name, const std::string& value) {
  env_[name] = value;
}

// ---- Static helpers ------------------------------------------------------------

std::string Cgi::HtmlHeader(const std::string& content_type) {
  return "Content-type: " + content_type + "\n\n";
}

std::string Cgi::DecodeURL(const std::string& url) {
  std::string result;
  result.reserve(url.size());
  size_t len = url.size();
  for (size_t i = 0; i < len; ) {
    if (url[i] == '%' && i + 2 < len) {
      result += Common::HexToChar(url.substr(i + 1, 2));
      i += 3;
    } else {
      result += url[i++];
    }
  }
  return result;
}

std::string Cgi::EncodeURL(const std::string& url) {
  static const char kHex[] = "0123456789ABCDEF";
  std::string result;
  result.reserve(url.size() * 3);
  for (unsigned char c : url) {
    if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
        (c >= 'A' && c <= 'Z') || c == '-' || c == '_' ||
        c == '.' || c == '~') {
      result += static_cast<char>(c);
    } else {
      result += '%';
      result += kHex[(c >> 4) & 0x0f];
      result += kHex[c & 0x0f];
    }
  }
  return result;
}

std::string Cgi::EncodeHTML(const std::string& src, bool blank_encode) {
  if (src.empty()) return "";
  std::string result = Common::Replace(src, "&", "&amp;");
  result = Common::Replace(result, "<", "&lt;");
  result = Common::Replace(result, ">", "&gt;");
  result = Common::Replace(result, "\"", "&quot;");
  if (blank_encode) {
    result = Common::Replace(result, "\t", "    ");
    result = Common::Replace(result, "  ", "&nbsp; ");
    result = Common::Replace(result, "\r\n", "<br>");
    result = Common::Replace(result, "\n", "<br>");
  }
  return result;
}

std::string Cgi::EncodeXML(const std::string& src) {
  if (src.empty()) return "";
  std::string result = Common::Replace(src, "&", "&amp;");
  result = Common::Replace(result, "<", "&lt;");
  result = Common::Replace(result, ">", "&gt;");
  result = Common::Replace(result, "\"", "&quot;");
  result = Common::Replace(result, "'", "&apos;");
  return result;
}

}  // namespace tinylib
