#include "tinylib_http.h"
#include "tinylib_common.h"
#include "tinylib_clientsocket.h"

namespace tinylib {

// ---- Url -----------------------------------------------------------------------

bool Url::IsValid() const { return !url_.empty(); }
std::string Url::GetUrl() const { return url_; }

std::string Url::TypeToString() const {
  switch (url_type_) { case HTTP: return "http"; case HTTPS: return "https"; case FTP: return "ftp"; }
  return "http";
}

std::string Url::GetDefaultPort() const {
  switch (url_type_) { case HTTP: return "80"; case HTTPS: return "443"; case FTP: return "21"; }
  return "80";
}

bool Url::IsDefaultPort() const { return GetFragment("port") == GetDefaultPort(); }

std::string Url::ToUrl() const {
  std::string r = TypeToString() + "://";
  std::string u = GetFragment("user"), p = GetFragment("pass");
  if (!u.empty()) r += u;
  if (!u.empty() && !p.empty()) r += ":" + p;
  if (!u.empty()) r += "@";
  r += GetFragment("domain");
  if (!IsDefaultPort()) r += ":" + GetFragment("port");
  r += GetRequest();
  return r;
}

std::string Url::GetRequest() const {
  std::string r, path = GetFragment("path"), q = GetFragment("query"), ref = GetFragment("ref");
  if (!path.empty()) r += path;
  if (!q.empty()) r += "?" + q;
  if (!ref.empty()) r += "#" + ref;
  return r;
}

bool Url::ParseUrl(const std::string &s_url) {
  std::string origin = Common::Trim(s_url, " ");
  if (origin.empty()) return false;
  Clear();
  std::string up;
  if (strncasecmp(origin.c_str(), "http://", 7) == 0) { url_type_ = HTTP; up = origin.substr(7); }
  else if (strncasecmp(origin.c_str(), "https://", 8) == 0) { url_type_ = HTTPS; up = origin.substr(8); }
  else if (strncasecmp(origin.c_str(), "ftp://", 6) == 0) { url_type_ = FTP; up = origin.substr(6); }
  else { url_type_ = HTTP; up = origin; }

  auto idx = up.find("/"), qi = up.find("?"), hi = up.find("#");
  if (qi < idx) up.insert(qi, "/");
  else if (hi < idx) up.insert(hi, "/");

  std::string auth;
  idx = up.find("/");
  if (idx == std::string::npos) { auth = up.substr(0, idx); up = ""; }
  else { auth = up.substr(0, idx); up = up.substr(idx); }

  std::string query;
  idx = up.find("?");
  if (idx != std::string::npos) { query = up.substr(idx + 1); up = up.substr(0, idx); }

  std::string ref;
  idx = query.rfind("#");
  if (idx != std::string::npos) { ref = query.substr(idx + 1); query = query.substr(0, idx); }

  if (up.empty()) up = "/";

  std::string user_info, host_port, user_name, password, domain, port;
  idx = auth.find("@");
  if (idx != std::string::npos) { host_port = auth.substr(idx + 1); user_info = auth.substr(0, idx); }
  else { host_port = auth; }

  idx = user_info.find(":");
  if (idx != std::string::npos) { password = user_info.substr(idx + 1); user_name = user_info.substr(0, idx); }
  else { user_name = user_info; }

  idx = host_port.find(":");
  if (idx != std::string::npos) { port = host_port.substr(idx + 1); domain = host_port.substr(0, idx); }
  else { port = GetDefaultPort(); domain = host_port; }

  fragments_["scheme"] = TypeToString();
  fragments_["user"]   = user_name;
  fragments_["pass"]   = password;
  fragments_["domain"] = Common::lower(domain);
  fragments_["port"]   = port;
  fragments_["path"]   = up;
  fragments_["query"]  = query;
  fragments_["ref"]    = ref;
  url_ = ToUrl();
  if (domain.find(".") == std::string::npos) return false;
  return true;
}

void Url::Specialize() { fragments_["path"] = SimplifyPath(GetPath()); url_ = ToUrl(); }
void Url::Clear() { fragments_.clear(); url_.clear(); }

std::string Url::GetScheme()   const { return TypeToString(); }
std::string Url::GetUserName() const { return GetFragment("user"); }
std::string Url::GetPassword() const { return GetFragment("pass"); }
std::string Url::GetDomain()   const { return GetFragment("domain"); }
std::string Url::GetPort()     const { return GetFragment("port"); }
std::string Url::GetPath()     const { return GetFragment("path"); }
std::string Url::GetQuery()    const { return GetFragment("query"); }
std::string Url::GetRef()      const { return GetFragment("ref"); }

std::string Url::GetFragment(const std::string &key) const {
  auto it = fragments_.find(key);
  return (it != fragments_.end()) ? it->second : "";
}

std::string Url::GetRelativePath() const {
  std::string p = GetPath();
  auto pos = p.rfind("/");
  return (pos == std::string::npos) ? "/" : p.substr(0, pos + 1);
}

std::string Url::GetRootPath() const {
  std::string r = TypeToString() + "://";
  std::string u = GetFragment("user"), pw = GetFragment("pass"), d = GetFragment("domain"), pt = GetFragment("port");
  if (!u.empty()) r += u;
  if (!u.empty() && !pw.empty()) r += ":" + pw;
  if (!u.empty()) r += "@";
  r += d;
  if (!IsDefaultPort()) r += ":" + pt;
  r += "/";
  return r;
}

Url Url::BuildWithRelativePath(const std::string &rel) const {
  std::string s;
  if (!rel.empty() && rel[0] == '/') s = rel.substr(1);
  else if (rel[0] == '#') { s = GetPath().substr(1); if (!GetQuery().empty()) s += "?" + GetQuery(); s += rel; }
  else s = GetRelativePath().substr(1) + rel;
  s = GetRootPath() + SimplifyPath("/" + s).substr(1);
  Url r; r.ParseUrl(s); return r;
}

std::string Url::SimplifyPath(const std::string &path) const {
  std::string r = path;
  size_t pos = 0;
  while (true) {
    size_t dp = r.find("./", pos);
    if (dp == std::string::npos) break;
    if (dp == 0 || r.at(dp - 1) == '/') r.erase(dp, 2); else pos = dp + 2;
  }
  if ((r.length() >= 2 && r.substr(r.length() - 2) == "/.") || r == ".") r.erase(r.length() - 1);
  pos = 0; size_t sp = 0;
  while (true) {
    size_t sd = r.find("/../", pos);
    if (sd == std::string::npos) break;
    if (sd == 0) { r.erase(0, 3); continue; }
    if (sd > 1 && r.substr(sd - 2, 2) == "..") { pos = sd + 4; continue; }
    sp = r.rfind('/', sd - 1); if (sp == std::string::npos) sp = 0;
    r.erase(sp, sd + 4 - sp - 1);
  }
  if (r.size() >= 3 && r.substr(r.size() - 3, 3) == "/..") {
    size_t sd = r.size() - 3;
    if (!(sd > 1 && r.substr(sd - 2, 2) == "..")) {
      sp = r.rfind('/', sd - 1); if (sp == std::string::npos) sp = 0;
      r.erase(sp + 1);
    }
  }
  return r;
}

// ---- Http (base) ----------------------------------------------------------------

std::string Http::GetHeader(const std::string &name) const {
  auto it = headers_.find(name);
  return (it != headers_.end()) ? it->second : "";
}
std::string Http::GetContentType() const { return GetHeader("Content-Type"); }
std::string Http::GetHost() const { return GetHeader("Host"); }
size_t Http::GetContentLength() const {
  std::string s = GetHeader("Content-Length");
  return s.empty() ? 0 : Common::strto<size_t>(s);
}

std::string Http::GenHeader() const {
  std::ostringstream oss;
  for (auto it = headers_.begin(); it != headers_.end(); ++it)
    if (!it->second.empty()) oss << it->first << ": " << it->second << "\r\n";
  return oss.str();
}

std::vector<std::string> Http::GetHeaderMulti(const std::string &name) const {
  std::vector<std::string> r;
  for (auto it = headers_.begin(); it != headers_.end(); ++it)
    if (strcasecmp(it->first.c_str(), name.c_str()) == 0) r.push_back(it->second);
  return r;
}

std::string Http::GetLine(const char **ptr) {
  std::string line; line.reserve(512);
  while (**ptr != '\r' && **ptr != '\n' && **ptr != '\0') { line.append(1, **ptr); (*ptr)++; }
  if (**ptr == '\r') (*ptr)++;
  (*ptr)++;
  return line;
}

std::string Http::GetLine(const char **ptr, int buf_len) {
  std::string line; line.reserve(512);
  int cur = 0;
  while (**ptr != '\r' && **ptr != '\n' && **ptr != '\0') {
    if (cur < buf_len) { line.append(1, **ptr); (*ptr)++; cur++; }
    else break;
  }
  if (**ptr == '\r') { if (cur < buf_len) { (*ptr)++; cur++; } }
  if (cur < buf_len) { (*ptr)++; cur++; }
  return line;
}

const char *Http::ParseHeader(const char *buffer, HeaderMap &headers) {
  headers.clear();
  const char **ptr = &buffer;
  long len = static_cast<long>(strlen(buffer));
  const char *start = buffer;
  while (true) {
    std::string line = GetLine(ptr);
    if (line.empty()) break;
    if (strncasecmp(line.c_str(), "GET ", 4) == 0 ||
        strncasecmp(line.c_str(), "POST ", 5) == 0 ||
        strncasecmp(line.c_str(), "OPTIONS ", 8) == 0 ||
        strncasecmp(line.c_str(), "HTTP/", 5) == 0) continue;
    auto colon = line.find(":");
    if (colon != std::string::npos)
      headers.insert(HeaderMap::value_type(Common::Trim(line.substr(0, colon), " "), Common::Trim(line.substr(colon + 1), " ")));
    if (static_cast<long>(*ptr - start) >= len) break;
  }
  return *ptr;
}

void Http::Reset() { headers_.clear(); head_length_ = 0; content_.clear(); is_chunked_ = false; }

// ---- HttpCookie ----------------------------------------------------------------

bool HttpCookie::MatchDomain(const std::string &cd, const std::string &domain) {
  std::string c = Common::lower(cd);
  if (c.find(".") != 0) c = "." + c;
  auto pos = c.find(".");
  if (pos == std::string::npos || (pos == 0 && c.rfind(".") == 0)) return false;
  std::string ld = Common::lower(domain);
  if (domain.length() >= c.length() && ld.compare(domain.length() - c.length(), c.length(), c) == 0) return true;
  if (ld == c.substr(1)) return true;
  return false;
}

size_t HttpCookie::MatchPath(const std::string &cp, const std::string &path) {
  if (cp.empty() || path.empty()) return 0;
  std::string a = (cp.at(cp.length()-1)=='/')?cp:cp+"/";
  std::string b = (path.at(path.length()-1)=='/')?path:path+"/";
  if (b.find(a) == 0) return a.length();
  return 0;
}

void HttpCookie::Clear() { cookies_.clear(); }

bool HttpCookie::FixDomain(const std::string &domain, std::string &fd) {
  if (domain.empty()) return false;
  fd = domain;
  if (domain.at(0) != '.') fd = "." + domain;
  if (fd.find(".") == fd.rfind(".")) return false;
  return true;
}

void HttpCookie::AddCookie(const Cookie &cookie, std::list<Cookie> &cookies) {
  std::string fd; if (!FixDomain(cookie.domain, fd)) return;
  Cookie nc = cookie; nc.domain = fd; if (nc.path.empty()) return;
  std::string name; if (nc.data.size() >= 1) name = nc.data.begin()->first;
  auto it = cookies.begin();
  while (it != cookies.end()) {
    if (IsCookieExpires(*it)) { cookies.erase(it++); }
    else if (strcasecmp(it->domain.c_str(), nc.domain.c_str()) == 0 && strcmp(it->path.c_str(), nc.path.c_str()) == 0 && it->is_secure == nc.is_secure) {
      if (it->expires == nc.expires) { nc.data.insert(it->data.begin(), it->data.end()); cookies.erase(it++); }
      else { if (it->data.find(name) != it->data.end()) it->data.erase(name); ++it; }
    } else { ++it; }
  }
  cookies.push_back(nc);
}

void HttpCookie::AddCookie(const Cookie &cookie) { AddCookie(cookie, cookies_); }
void HttpCookie::AddCookie(const std::list<Cookie> &cl) { for (auto &c : cl) AddCookie(c); }

void HttpCookie::AddCookie(const std::string &rsp_url, const std::vector<std::string> &v_cookies) {
  Url url; url.ParseUrl(rsp_url);
  std::string domain = Common::lower(url.GetDomain()), path = url.GetPath();
  for (size_t i = 0; i < v_cookies.size(); i++) {
    std::vector<std::string> parts = Common::sepstr<std::string>(v_cookies[i], ";");
    Cookie c; c.is_secure = false; c.expires = 0;
    for (size_t j = 0; j < parts.size(); ++j) {
      auto eq = parts[j].find("=");
      std::string n, v;
      if (eq != std::string::npos) { n = Common::Trim(parts[j].substr(0, eq), " "); v = Common::Trim(parts[j].substr(eq + 1)); }
      else n = Common::Trim(parts[j]);
      if (strcasecmp(n.c_str(), "secure") == 0) c.is_secure = true;
      else if (strcasecmp(n.c_str(), "expires") == 0) {
        struct tm tm_val; v = Common::Replace(v, "-", " ");
        if (v.length() == 27 && v.at(11) == ' ' && v.at(14) == ' ') {
          int year = Common::strto<int>(v.substr(12, 2));
          if (year >= 69 && year <= 99) v = v.substr(0, 12) + "19" + v.substr(12);
          else v = v.substr(0, 12) + "20" + v.substr(12);
        }
        Common::strgmt2tm(v, tm_val); c.expires = timegm(&tm_val);
      }
      else if (strcasecmp(n.c_str(), "path") == 0) c.path = v;
      else if (strcasecmp(n.c_str(), "domain") == 0) c.domain = v;
      else if (strcasecmp(n.c_str(), "httponly") == 0) { /* TODO */ }
      else c.data.insert(CookieData::value_type(n, v));
    }
    if (c.domain.empty()) c.domain = domain;
    if (!FixDomain(c.domain, c.domain)) continue;
    if (!MatchDomain(c.domain, domain)) continue;
    if (c.path.empty()) { std::string req = path; auto pos = req.rfind("/"); c.path = (pos == std::string::npos) ? "/" : req.substr(0, pos+1); }
    if (!MatchPath(c.path, path)) continue;
    AddCookie(c);
  }
}

bool HttpCookie::IsCookieExpires(const Cookie &c) const { return (c.expires != 0 && c.expires < time(nullptr)); }

size_t HttpCookie::IsCookieMatch(const Cookie &c, const Url &url) const {
  if (!MatchDomain(c.domain, url.GetDomain())) return 0;
  size_t len = MatchPath(c.path, url.GetPath()); if (len == 0) return 0;
  if (c.is_secure && url.GetType() != Url::HTTPS) return 0;
  return len;
}

void HttpCookie::GetCookieForURL(const std::string &req_url, std::list<Cookie> &cookies) {
  Url url; url.ParseUrl(req_url); cookies.clear();
  for (auto it = cookies_.begin(); it != cookies_.end();) {
    if (IsCookieExpires(*it)) { cookies_.erase(it++); continue; }
    if (IsCookieMatch(*it, url) == 0) { ++it; continue; }
    cookies.push_back(*it); ++it;
  }
}

void HttpCookie::GetCookieForURL(const std::string &req_url, std::string &cookie_str) {
  std::list<Cookie> cookies; cookie_str.clear();
  GetCookieForURL(req_url, cookies);
  for (auto it = cookies.begin(); it != cookies.end(); ++it)
    for (auto itd = it->data.begin(); itd != it->data.end(); ++itd)
      if (!itd->first.empty() && !itd->second.empty() && Common::lower(itd->second) != "null" && Common::lower(itd->second) != "deleted")
        cookie_str += itd->first + "=" + itd->second + "; ";
  if (cookie_str.length() >= 2) cookie_str = cookie_str.substr(0, cookie_str.length() - 2);
}

std::list<HttpCookie::Cookie> HttpCookie::GetSerializeCookie(std::time_t t) {
  std::list<Cookie> r;
  for (auto it = cookies_.begin(); it != cookies_.end();) {
    if (IsCookieExpires(*it)) { cookies_.erase(it++); continue; }
    if (it->expires != 0) r.push_back(*it);
    ++it;
  }
  return r;
}

std::list<HttpCookie::Cookie> HttpCookie::GetAllCookie() { DeleteExpires(time(nullptr)); return cookies_; }

void HttpCookie::DeleteExpires(std::time_t t, bool erase_session) {
  for (auto it = cookies_.begin(); it != cookies_.end();) {
    if ((erase_session && it->expires == 0) || IsCookieExpires(*it)) cookies_.erase(it++);
    else ++it;
  }
}

// ---- HttpResponse ---------------------------------------------------------------

void HttpResponse::ParseResponseHeader(const char *buffer) {
  const char **ptr = &buffer;
  header_line_ = Common::Trim(GetLine(ptr));

  auto pos = header_line_.find(' ');
  if (pos != std::string::npos) {
    version_ = header_line_.substr(0, pos);
    std::string left = Common::Trim(header_line_.substr(pos));
    auto pos1 = left.find(' ');
    if (pos1 != std::string::npos) {
      status_ = Common::strto<int>(left.substr(0, pos1));
      about_  = Common::Trim(left.substr(pos1 + 1));
    } else {
      status_ = Common::strto<int>(left);
      about_  = "";
    }
    ParseHeader(*ptr, headers_);
    return;
  } else {
    version_ = header_line_;
    status_  = 0;
    about_   = "";
  }
}

void HttpResponse::Reset() {
  Http::Reset();
  status_ = 200;
  about_  = "OK";
  version_ = "HTTP/1.1";
  tmp_content_length_ = 0;
}

std::vector<std::string> HttpResponse::GetSetCookie() const {
  return GetHeaderMulti("Set-Cookie");
}

bool HttpResponse::IncrementDecode(std::string &s_buffer) {
  if (head_length_ == 0) {
    auto pos = s_buffer.find("\r\n\r\n");
    if (pos == std::string::npos) return false;

    ParseResponseHeader(s_buffer.c_str());
    if (status_ == 204) return false;

    auto it = headers_.find("Content-Length");
    if (it != headers_.end()) {
      tmp_content_length_ = GetContentLength();
    } else {
      tmp_content_length_ = static_cast<size_t>(-1);
    }

    head_length_ = pos + 4;
    s_buffer = s_buffer.substr(head_length_);

    if ((status_ == 301 || status_ == 302) && !GetHeader("Location").empty())
      return true;

    is_chunked_ = (GetHeader("Transfer-Encoding") == "chunked");
    EraseHeader("Transfer-Encoding");
  }

  if (is_chunked_) {
    while (true) {
      auto pos = s_buffer.find("\r\n");
      if (pos == std::string::npos) return false;

      std::string chunk_size_str = s_buffer.substr(0, pos);
      int chunk_size = strtol(chunk_size_str.c_str(), nullptr, 16);
      if (chunk_size <= 0) break;

      if (s_buffer.length() >= pos + 2 + static_cast<size_t>(chunk_size) + 2) {
        content_ += s_buffer.substr(pos + 2, chunk_size);
        s_buffer = s_buffer.substr(pos + 2 + chunk_size + 2);
      } else {
        return false;
      }
      SetContentLength(GetContent().length());
    }

    s_buffer = "";
    if (tmp_content_length_ == 0 || tmp_content_length_ == static_cast<size_t>(-1))
      SetContentLength(GetContent().length());
    return true;
  } else {
    if (tmp_content_length_ == 0) {
      content_ += s_buffer; s_buffer = "";
      SetContentLength(GetContent().length());
      return true;
    } else if (tmp_content_length_ == static_cast<size_t>(-1)) {
      content_ += s_buffer; s_buffer = "";
      SetContentLength(GetContent().length());
      return false;
    } else {
      content_ += s_buffer; s_buffer = "";
      size_t now = GetContent().length();
      if (tmp_content_length_ > now) return false;
      return true;
    }
  }
}

bool HttpResponse::Decode(const std::string &s_buffer) {
  auto pos = s_buffer.find("\r\n\r\n");
  if (pos == std::string::npos) return false;

  std::string tmp = s_buffer;
  IncrementDecode(tmp);

  if ((tmp_content_length_ == 0 || tmp_content_length_ == static_cast<size_t>(-1)) && !is_chunked_)
    return true;

  return GetContentLength() + GetHeadLength() <= s_buffer.length();
}

bool HttpResponse::Decode(const char *buffer, size_t length) {
  assert(buffer != nullptr);
  const char *p = strstr(buffer, "\r\n\r\n");
  if (p == nullptr) return false;

  std::string tmp(buffer, length);
  bool ret = IncrementDecode(tmp);
  if (is_chunked_ && !ret) return false;

  if ((tmp_content_length_ == 0 || tmp_content_length_ == static_cast<size_t>(-1)) && !is_chunked_)
    return true;

  return (GetContentLength() + GetHeadLength() <= length);
}

std::string HttpResponse::Encode() const {
  std::ostringstream os;
  os << version_ << " " << status_ << " " << about_ << "\r\n";
  os << GenHeader();
  os << "\r\n";
  os << content_;
  return os.str();
}

void HttpResponse::Encode(std::vector<char> &buffer) const {
  buffer.clear();
  std::string s = Encode();
  buffer.resize(s.length());
  memcpy(&buffer[0], s.c_str(), s.length());
}

void HttpResponse::SetResponse(int status, const std::string &about, const std::string &body) {
  status_ = status; about_ = about; content_ = body;
  std::ostringstream os; os << version_ << " " << status_ << " " << about_;
  header_line_ = os.str();
  SetHeader("Content-Length", Common::Tostr(content_.length()));
}

void HttpResponse::SetResponse(int status, const std::string &about, const char *buffer, size_t length) {
  status_ = status; about_ = about;
  std::ostringstream os; os << version_ << " " << status_ << " " << about_;
  header_line_ = os.str();
  if (buffer != nullptr && length > 0) content_.assign(buffer, length);
  else content_.clear();
  SetHeader("Content-Length", Common::Tostr(content_.length()));
}

void HttpResponse::SetResponse(const char *buffer, size_t length) {
  SetResponse(200, "OK", buffer, length);
}

// ---- HttpRequest ----------------------------------------------------------------

void HttpRequest::Reset() {
  Http::Reset();
  http_url_.Clear();
}

std::string HttpRequest::RequestType2str(int type) const {
  switch (type) {
    case REQUEST_GET:     return "GET";
    case REQUEST_POST:    return "POST";
    case REQUEST_OPTIONS: return "OPTIONS";
    default: assert(false); return "";
  }
}

std::vector<std::string> HttpRequest::GetCookie() {
  std::vector<std::string> result;
  for (auto it = headers_.begin(); it != headers_.end(); ++it) {
    if (it->first == "Cookie") result.push_back(it->second);
  }
  return result;
}

void HttpRequest::ParseUrl(const std::string &url) {
  http_url_.ParseUrl(url);
  if (GetHeader("Host").empty()) {
    std::string port = http_url_.IsDefaultPort() ? "" : ":" + http_url_.GetPort();
    SetHost(http_url_.GetDomain() + port);
  }
}

void HttpRequest::Encode(int request_type, std::ostream &os) {
  os << RequestType2str(request_type) << " " << http_url_.GetRequest() << " HTTP/1.1\r\n";
  os << GenHeader();
  os << "\r\n";
}

void HttpRequest::SetGetRequest(const std::string &url, bool new_create_host) {
  if (new_create_host) EraseHeader("Host");
  ParseUrl(url);
  request_type_ = REQUEST_GET;
  content_ = "";
  EraseHeader("Content-Length");
}

void HttpRequest::SetPostRequest(const std::string &url, const std::string &post_body, bool new_create_host) {
  if (new_create_host) EraseHeader("Host");
  ParseUrl(url);
  request_type_ = REQUEST_POST;
  content_ = post_body;
  SetHeader("Content-Length", Common::Tostr(content_.length()));
}

void HttpRequest::SetOptionsRequest(const std::string &url, bool new_create_host) {
  if (new_create_host) EraseHeader("Host");
  ParseUrl(url);
  request_type_ = REQUEST_OPTIONS;
  content_ = "";
  EraseHeader("Content-Length");
}

void HttpRequest::SetPostRequest(const std::string &url, const char *buffer, size_t length, bool new_create_host) {
  assert(buffer != nullptr);
  if (new_create_host) EraseHeader("Host");
  ParseUrl(url);
  request_type_ = REQUEST_POST;
  if (length > 0) content_.assign(buffer, length);
  else content_.clear();
  SetHeader("Content-Length", Common::Tostr(content_.length()));
}

std::string HttpRequest::Encode() {
  std::ostringstream os;
  if (request_type_ == REQUEST_GET) {
    Encode(REQUEST_GET, os);
  } else if (request_type_ == REQUEST_POST) {
    SetContentLength(content_.length());
    Encode(REQUEST_POST, os);
    os << content_;
  } else if (request_type_ == REQUEST_OPTIONS) {
    Encode(REQUEST_OPTIONS, os);
  }
  return os.str();
}

void HttpRequest::Encode(std::vector<char> &buffer) {
  buffer.clear();
  std::string s = Encode();
  buffer.resize(s.length());
  memcpy(&buffer[0], s.c_str(), s.length());
}

bool HttpRequest::Decode(const std::string &s_buffer) {
  return Decode(s_buffer.c_str(), s_buffer.length());
}

bool HttpRequest::Decode(const char *buffer, size_t length) {
  assert(buffer != nullptr);

  if (strncasecmp(buffer, "GET ", 4) != 0 &&
      strncasecmp(buffer, "POST ", 5) != 0 &&
      strncasecmp(buffer, "OPTIONS ", 5) != 0) {
    throw HttpRequestException(
        "[HttpRequest::checkRequest] protocol not support, only support GET POST and OPTIONS");
  }

  if (strstr(buffer, "\r\n\r\n") == nullptr) return false;

  head_length_ = ParseRequestHeader(buffer);

  bool b_chunk = (GetHeader("Transfer-Encoding") == "chunked");

  if (b_chunk) {
    std::string tmp(buffer + head_length_, length - head_length_);
    while (true) {
      auto pos = tmp.find("\r\n");
      if (pos == std::string::npos) return false;

      std::string chunk_size_str = tmp.substr(0, pos);
      int chunk_size = strtol(chunk_size_str.c_str(), nullptr, 16);
      if (chunk_size <= 0) break;

      if (tmp.length() >= pos + 2 + static_cast<size_t>(chunk_size) + 2) {
        content_ += tmp.substr(pos + 2, chunk_size);
        tmp = tmp.substr(pos + 2 + chunk_size + 2);
      } else {
        return false;
      }
      SetContentLength(GetContent().length());
    }
  } else {
    content_.assign(buffer + head_length_, length - head_length_);
  }

  return (GetContentLength() + GetHeadLength() == length);
}

bool HttpRequest::CheckRequest(const char *buffer, size_t len) {
  if (strncasecmp(buffer, "GET ", 4) != 0 &&
      strncasecmp(buffer, "POST ", 5) != 0 &&
      strncasecmp(buffer, "OPTIONS ", 5) != 0) {
    throw HttpRequestException(
        "[HttpRequest::checkRequest] protocol not support, only support GET POST and OPTIONS");
  }

  const char *p = strstr(buffer, "\r\n\r\n");
  if (p == nullptr) return false;

  size_t head_len = (p - buffer) + 4;
  const char **ptr = &buffer;
  bool b_chunk = false;

  while (true) {
    size_t move_len = (*ptr) - buffer;
    if (move_len >= head_len) break;

    size_t line_len = 0;
    std::string line = GetLine(ptr, head_len - move_len);
    if (line.empty()) { line_len = 0; }
    else if (strncasecmp(line.c_str(), "Transfer-Encoding:", 18) == 0) {
      b_chunk = (Common::Trim(line.substr(18)) == "chunked");
      if (b_chunk) break;
    } else if (strncasecmp(line.c_str(), "Content-Length:", 15) != 0) {
      continue;
    } else {
      line_len = Common::strto<size_t>(Common::Trim(line.substr(15), " "));
    }

    if (line_len + (p - buffer) + 4 <= len) return true;
    else break;
  }

  if (b_chunk) {
    int remain = len - head_len;
    const char *cur = p + 4;
    while (true) {
      p = strstr(cur, "\r\n");
      if (p == nullptr) return false;

      int chunk_size = strtol(std::string(cur, p - cur).c_str(), nullptr, 16);
      if (chunk_size <= 0) return true;

      int move = (p - cur) + 2 + chunk_size + 2;
      if (remain >= move) {
        remain -= move;
        cur = p + 2 + chunk_size + 2;
      } else {
        return false;
      }
    }
  }

  return false;
}

size_t HttpRequest::ParseRequestHeader(const char *buffer) {
  const char *orig = buffer;
  const char **ptr = &buffer;

  std::string line = GetLine(ptr);
  auto pos = line.find(" ");
  if (pos == std::string::npos)
    throw HttpRequestException("[HttpRequest::parseRequestHeader] http request format error: " + line);

  std::string method = Common::Trim(line.substr(0, pos));
  if (method == "GET") request_type_ = REQUEST_GET;
  else if (method == "POST") request_type_ = REQUEST_POST;
  else if (method == "OPTIONS") request_type_ = REQUEST_OPTIONS;
  else throw HttpRequestException("[HttpRequest::parseRequestHeader] http request command error: " + method);

  auto pos1 = line.rfind(" ");
  if (pos1 == std::string::npos || pos1 <= pos)
    throw HttpRequestException("[HttpRequest::parseRequestHeader] http request format error: " + line);

  std::string url = Common::Trim(line.substr(pos + 1, pos1 - pos));
  std::string version = Common::upper(Common::Trim(line.substr(pos1 + 1)));
  if (version != "HTTP/1.1" && version != "HTTP/1.0") version = "HTTP/1.1";

  size_t n = ParseHeader(*ptr, headers_) - orig;

  if (strncasecmp(url.c_str(), "https://", 8) != 0) {
    if (strncasecmp(url.c_str(), "http://", 7) != 0)
      url = "http://" + GetHost() + url;
  }

  ParseUrl(url);

  return n;
}

void HttpRequest::GetHostPort(std::string &domain, uint32_t &port) {
  domain = http_url_.GetDomain();
  port   = Common::strto<uint32_t>(http_url_.GetPort());
}

int HttpRequest::DoRequest(HttpResponse &response, int timeout_ms) {
  SetConnection("close");

  std::string send_buffer = Encode();

  std::string host;
  uint32_t port;
  GetHostPort(host, port);

  TcpClient tcp_client;
  tcp_client.Init(host, static_cast<int>(port), timeout_ms);

  int ret = tcp_client.Send(send_buffer.c_str(), send_buffer.length());
  if (ret != static_cast<int>(SocketError::kSuccess)) return ret;

  response.Reset();

  std::string s_buffer;
  char *tmp = new char[10240];
  size_t recv_len = 10240;

  while (true) {
    recv_len = 10240;
    ret = tcp_client.Recv(tmp, recv_len);

    if (ret == static_cast<int>(SocketError::kSuccess))
      s_buffer.append(tmp, recv_len);

    const int kSuccess = static_cast<int>(SocketError::kSuccess);
    const int kClose   = static_cast<int>(SocketError::kClose);

    if (ret == kSuccess) {
      if (response.IncrementDecode(s_buffer)) {
        delete[] tmp;
        return kSuccess;
      }
      continue;
    } else if (ret == kClose) {
      delete[] tmp;
      response.IncrementDecode(s_buffer);
      return kSuccess;
    } else {
      delete[] tmp;
      return ret;
    }
  }
}

}  // namespace tinylib
