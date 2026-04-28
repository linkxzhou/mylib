#pragma once

// Copyright (c) 2025 tinylib
//
// tc_http.h - HTTP protocol parsing and construction
//
// Provides HttpRequest and HttpResponse classes for:
// - HTTP request parsing (GET/POST/OPTIONS)
// - HTTP response parsing and generation
// - Chunked transfer encoding support
// - Cookie management
// - URL parsing
//
// Thread safety: NOT thread-safe. External synchronization required.

#include "tinylib_exception.h"
#include "tinylib_common.h"
#include "tinylib_autoptr.h"
#include "tinylib_thread.h"
#include "tinylib_socket.h"

#include <cassert>
#include <ctime>
#include <list>
#include <map>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

namespace tinylib {

// ---- Exceptions ----------------------------------------------------------------

/**
 * @brief Exception for HTTP protocol errors.
 */
struct HttpException : public Exception {
  explicit HttpException(const std::string &msg) : Exception(msg) {}
  ~HttpException() noexcept override = default;
};

/**
 * @brief Exception for HTTP response parsing errors.
 */
struct HttpResponseException : public HttpException {
  explicit HttpResponseException(const std::string &msg) : HttpException(msg) {}
  ~HttpResponseException() noexcept override = default;
};

/**
 * @brief Exception for HTTP request parsing errors.
 */
struct HttpRequestException : public HttpException {
  explicit HttpRequestException(const std::string &msg) : HttpException(msg) {}
  ~HttpRequestException() noexcept override = default;
};

// ---- Url -----------------------------------------------------------------------

/**
 * @brief Simple URL parser.
 *
 * Example: ftp://user:password@www.qq.com:8080/abc/dev/query?a=b&c=3#ref
 *   scheme:   ftp
 *   user:     user
 *   password: password
 *   domain:   www.qq.com
 *   port:     8080
 *   path:     /abc/dev/query
 *   query:    a=b&c=3
 *   ref:      ref
 *   request:  /abc/dev/query?a=b&c=3#ref
 *   relative_path: /abc/dev/
 *   root_path:     ftp://user:password@www.qq.com:8080/
 */
class Url {
 public:
  /// URL protocol type
  enum UrlType { HTTP, HTTPS, FTP };

  Url() : url_type_(HTTP) {}

  /**
   * @brief Parse a URL string (must be absolute).
   * @param url The URL string to parse.
   * @return true on success, false on failure.
   */
  bool ParseUrl(const std::string &url);

  /// Reset all fields.
  void Clear();

  std::string GetScheme()       const;
  std::string GetUserName()     const;
  std::string GetPassword()     const;
  std::string GetDomain()       const;
  std::string GetPort()         const;
  bool        IsDefaultPort()   const;
  std::string GetPath()         const;
  std::string GetQuery()        const;

  /**
   * @brief Get the request part (path + query + ref), e.g. /abc?a=b#ref.
   */
  std::string GetRequest()      const;

  std::string GetRef()          const;
  bool        IsValid()         const;
  std::string GetUrl()          const;
  int         GetType()         const { return url_type_; }

  std::string GetRelativePath() const;
  std::string GetRootPath()     const;

  /**
   * @brief Build a new Url by combining this URL with a relative path.
   * @param relative_url The relative URL string.
   * @return The resulting Url object.
   */
  Url BuildWithRelativePath(const std::string &relative_url) const;

  /// Simplify the path (resolve ./  and ../ segments).
  void Specialize();

 protected:
  std::string ToUrl()                const;
  std::string GetFragment(const std::string &key) const;
  std::string TypeToString()         const;
  std::string GetDefaultPort()       const;
  std::string SimplifyPath(const std::string &path) const;

 protected:
  std::string url_;
  int         url_type_ = HTTP;
  std::map<std::string, std::string> fragments_;
};

// ---- Http (base) ----------------------------------------------------------------

/**
 * @brief Base class for HTTP message parsing and construction.
 *
 * Manages headers, content, and provides common parsing utilities.
 */
class Http {
 public:
  Http() { Reset(); SetConnection("close"); }

  /// Case-insensitive comparator for header names.
  struct HeaderCmp {
    bool operator()(const std::string &a, const std::string &b) const {
      return Common::upper(a) < Common::upper(b);
    }
  };

  typedef std::multimap<std::string, std::string, HeaderCmp> HeaderMap;

  // --- Header manipulation ---

  void EraseHeader(const std::string &name) { headers_.erase(name); }

  void SetCacheControl(const std::string &value) {
    SetHeader("Cache-Control", value);
  }
  void SetConnection(const std::string &value) {
    SetHeader("Connection", value);
  }
  void SetContentType(const std::string &value) {
    SetHeader("Content-Type", value);
  }
  void SetContentLength(size_t length) {
    SetHeader("Content-Length", Common::Tostr(length));
  }
  void SetReferer(const std::string &value) {
    SetHeader("Referer", value);
  }
  void SetHost(const std::string &value) {
    SetHeader("Host", value);
  }
  void SetAcceptEncoding(const std::string &value) {
    SetHeader("Accept-Encoding", value);
  }
  void SetAcceptLanguage(const std::string &value) {
    SetHeader("Accept-Language", value);
  }
  void SetAccept(const std::string &value) {
    SetHeader("Accept", value);
  }
  void SetTransferEncoding(const std::string &value) {
    SetHeader("Transfer-Encoding", value);
  }

  /**
   * @brief Set a header value. For Set-Cookie/Cookie, values are appended
   *        (multiple values allowed). For others, existing values are replaced.
   */
  void SetHeader(const std::string &name, const std::string &value) {
    std::string upper_name = Common::upper(name);
    if (upper_name != "SET-COOKIE" && upper_name != "COOKIE") {
      headers_.erase(name);
    }
    headers_.insert(HeaderMap::value_type(name, value));
  }

  /// Append a header value (allows duplicates for any header).
  void SetHeaderMulti(const std::string &name, const std::string &value) {
    headers_.insert(HeaderMap::value_type(name, value));
  }

  /// Get all values for a header (e.g. multiple Set-Cookie values).
  std::vector<std::string> GetHeaderMulti(const std::string &name) const;

  // --- Content & header accessors ---

  size_t      GetContentLength() const;
  std::string GetHost()          const;
  size_t      GetHeadLength()    const { return head_length_; }
  std::string GetContent()       const { return content_; }

  /**
   * @brief Set HTTP body content.
   * @param content  The body content.
   * @param update_content_length  If true, update Content-Length header.
   */
  void SetContent(const std::string &content,
                  bool update_content_length = false) {
    content_ = content;
    if (update_content_length) {
      EraseHeader("Content-Length");
      if (content_.length() > 0) SetContentLength(content_.length());
    }
  }

  std::string GetContentType() const;
  std::string GetHeader(const std::string &name) const;
  const HeaderMap &GetHeaders() const { return headers_; }

  /// Reset all state.
  void Reset();

  /// Read one line terminated by \\r\\n.
  static std::string GetLine(const char **ptr);
  static std::string GetLine(const char **ptr, int buf_len);

  /// Generate header string (one header per line, \\r\\n terminated).
  std::string GenHeader() const;

  /// Whether the content uses chunked transfer encoding.
  bool IsChunked() const { return is_chunked_; }

  /**
   * @brief Parse raw header text into a HeaderMap.
   * @return Pointer past the last parsed header line.
   */
  static const char *ParseHeader(const char *buffer, HeaderMap &headers);

 public:
  HeaderMap headers_;
  std::map<std::string, std::string> all_headers_;
  size_t head_length_ = 0;
  std::string content_;
  bool is_chunked_ = false;
};

// ---- HttpCookie ----------------------------------------------------------------

/**
 * @brief HTTP Cookie manager.
 *
 * Parses Set-Cookie headers, stores cookies, and provides matching
 * cookies for a given URL.
 */
class HttpCookie {
 public:
  typedef std::map<std::string, std::string, Http::HeaderCmp> CookieData;

  struct Cookie {
    CookieData    data;
    std::string   domain;
    std::string   path;
    std::time_t   expires = 0;  // 0 = session-only
    bool          is_secure = false;
  };

  void Clear();

  /**
   * @brief Parse Set-Cookie headers from an HTTP response.
   * @param rsp_url  The URL of the HTTP response.
   * @param cookies  Vector of Set-Cookie header strings.
   */
  void AddCookie(const std::string &rsp_url,
                 const std::vector<std::string> &cookies);
  void AddCookie(const Cookie &cookie);
  void AddCookie(const std::list<Cookie> &cookies);

  /**
   * @brief Get matching cookies for a URL (without Domain/Path fields).
   */
  void GetCookieForURL(const std::string &req_url,
                        std::list<Cookie> &cookies);
  void GetCookieForURL(const std::string &req_url,
                        std::string &cookie_str);

  /// Check if sCookieDomain matches sDomain per RFC rules.
  static bool MatchDomain(const std::string &cookie_domain,
                           const std::string &domain);

  /// Return the length of path match.
  static size_t MatchPath(const std::string &cookie_path,
                           const std::string &path);

  std::list<Cookie> GetAllCookie();

  /**
   * @brief Delete expired cookies.
   * @param t  Current time; cookies with expires < t are removed.
   * @param erase_session  If true, also remove session cookies (expires=0).
   */
  void DeleteExpires(std::time_t t, bool erase_session = false);

  /// Get serializable (non-session) cookies with expires > t.
  std::list<Cookie> GetSerializeCookie(std::time_t t);

 protected:
  size_t IsCookieMatch(const Cookie &cookie, const Url &url) const;
  bool   IsCookieExpires(const Cookie &cookie) const;
  void   AddCookie(const Cookie &cookie, std::list<Cookie> &cookies);
  bool   FixDomain(const std::string &domain, std::string &fixed_domain);

 protected:
  std::list<Cookie> cookies_;
};

// ---- HttpResponse --------------------------------------------------------------

/**
 * @brief HTTP response message.
 *
 * Supports incremental decoding, chunked transfer encoding,
 * and response generation.
 */
class HttpResponse : public Http {
 public:
  HttpResponse() { Reset(); }

  void Reset();

  /**
   * @brief Incrementally decode an HTTP response.
   *
   * Append received data to sBuffer; automatically parses headers and body.
   * @param s_buffer  In/out: remaining unparsed data.
   * @return true if a complete response has been received.
   */
  bool IncrementDecode(std::string &s_buffer);

  /**
   * @brief Decode a complete HTTP response from a string.
   * @return true if the response is complete.
   */
  bool Decode(const std::string &s_buffer);
  bool Decode(const char *buffer, size_t length);

  /// Encode the response into a string.
  std::string Encode() const;
  /// Encode the response into a vector<char>.
  void Encode(std::vector<char> &buffer) const;

  std::string GetResponseHeaderLine() const { return header_line_; }
  int         GetStatus()  const { return status_; }
  void        SetStatus(int s)   { status_ = s; }
  std::string GetAbout()   const { return about_; }
  void        SetAbout(const std::string &a) { about_ = a; }
  std::string GetVersion() const { return version_; }
  void        SetVersion(const std::string &v) { version_ = v; }

  /**
   * @brief Set response status line and body.
   * @param status  HTTP status code (e.g. 200).
   * @param about   Status text (e.g. "OK").
   * @param body    Response body content.
   */
  void SetResponse(int status = 200, const std::string &about = "OK",
                   const std::string &body = "");
  void SetResponse(int status, const std::string &about,
                   const char *buffer, size_t length);
  void SetResponse(const char *buffer, size_t length);

  void SetServer(const std::string &value) { SetHeader("Server", value); }
  void SetSetCookie(const std::string &value) {
    SetHeader("Set-Cookie", value);
  }
  std::vector<std::string> GetSetCookie() const;

  void ParseResponseHeader(const char *buffer);

 protected:
  int         status_ = 200;
  std::string about_  = "OK";
  std::string version_ = "HTTP/1.1";
  std::string header_line_;
  size_t      tmp_content_length_ = 0;
};

// ---- HttpRequest ---------------------------------------------------------------

/**
 * @brief HTTP request message.
 *
 * Supports GET/POST/OPTIONS methods, URL parsing, and synchronous
 * request execution via TcpClient.
 */
class HttpRequest : public Http {
 public:
  enum RequestType { REQUEST_GET, REQUEST_POST, REQUEST_OPTIONS };

  HttpRequest() {
    Reset();
    SetUserAgent("HttpRequest");
  }

  /// Check if a raw buffer contains a complete HTTP request.
  static bool CheckRequest(const char *buffer, size_t len);

  void Reset();

  void SetUserAgent(const std::string &value) {
    SetHeader("User-Agent", value);
  }
  void SetCookie(const std::string &value) { SetHeader("Cookie", value); }
  std::vector<std::string> GetCookie();

  /**
   * @brief Decode an HTTP request from a string.
   * @throw HttpRequestException on protocol errors.
   * @return true if the request is complete.
   */
  bool Decode(const std::string &s_buffer);
  bool Decode(const char *buffer, size_t length);

  /// Encode the request into a string.
  std::string Encode();
  void Encode(std::vector<char> &buffer);

  void SetGetRequest(const std::string &url, bool new_create_host = false);
  void SetPostRequest(const std::string &url,
                      const std::string &post_body,
                      bool new_create_host = false);
  void SetPostRequest(const std::string &url, const char *buffer,
                      size_t length, bool new_create_host = false);
  void SetOptionsRequest(const std::string &url,
                          bool new_create_host = false);

  void GetHostPort(std::string &domain, uint32_t &port);

  /**
   * @brief Execute a synchronous HTTP request.
   * @param response  The HttpResponse object to fill.
   * @param timeout_ms  Timeout in milliseconds.
   * @return 0 on success, <0 on failure (see SocketError codes).
   */
  int DoRequest(HttpResponse &response, int timeout_ms = 3000);

  bool IsGET()     const { return request_type_ == REQUEST_GET; }
  bool IsPOST()    const { return request_type_ == REQUEST_POST; }
  bool IsOPTIONS() const { return request_type_ == REQUEST_OPTIONS; }

  const Url &GetURL() const { return http_url_; }
  std::string GetOriginRequest() const { return http_url_.GetUrl(); }
  std::string GetRequest()     const { return http_url_.GetRequest(); }
  std::string GetRequestUrl()  const { return http_url_.GetPath(); }
  std::string GetRequestParam() const { return http_url_.GetQuery(); }

  size_t ParseRequestHeader(const char *buffer);

  std::string RequestType2str(int type) const;

 protected:
  void Encode(int request_type, std::ostream &os);
  void ParseUrl(const std::string &url);

 protected:
  Url http_url_;
  int request_type_ = REQUEST_GET;
};

}  // namespace tinylib
