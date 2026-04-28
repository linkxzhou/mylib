#ifndef TINYLIB_TC_CGI_H_
#define TINYLIB_TC_CGI_H_

#include "tinylib_exception.h"
#include <istream>
#include <map>
#include <sstream>
#include <vector>

namespace tinylib {
/////////////////////////////////////////////////
/**
 * @file tc_cgi.h
 * @brief CGI处理类
 *
 * 提供CGI参数解析、Cookie处理、文件上传等功能
 *
 * @author jarodruan@tencent.com
 */
/////////////////////////////////////////////////
class Cgi;
class CgiUpload;
// HttpRequest is forward-declared here; include tc_http.h for full definition.
class HttpRequest;

/**
 * @brief CGI异常类
 *
 * 用于处理CGI相关的异常情况
 */
struct CgiException : public Exception {
  explicit CgiException(const std::string& buffer) : Exception(buffer) {}
  CgiException(const std::string& buffer, int err) : Exception(buffer, err) {}
  ~CgiException() noexcept override = default;
};

/**
 * @brief 全局的友元函数，重载输出运算符
 *
 * 用于配合Common::tostr将vector<CgiUpload>输出到流中
 */
std::ostream &operator<<(std::ostream &os, const CgiUpload &cgi_upload);

/**
 * @brief CGI上传文件信息类
 *
 * 通过该类可以获取CGI上传的文件信息，包括文件名、大小、是否超过限制等
 */
class CgiUpload {
public:
  friend std::ostream &operator<<(std::ostream &os, const CgiUpload &cgi_upload);

  /**
   * @brief 构造函数
   */
  CgiUpload()
      : file_name_(""), real_file_name_(""), server_file_name_(""), size_(0),
        over_size_(false) {}

  /**
   * @brief 拷贝构造函数
   */
  CgiUpload(const CgiUpload &cgi_upload);

  /**
   * @brief 赋值运算符
   */
  CgiUpload &operator=(const CgiUpload &cgi_upload);

  /**
   * @brief 获取上传文件信息字符串
   *
   * @return 上传文件的详细信息
   */
  std::string ToString() const;

  /**
   * @brief 获取客户端表单INPUT上传控件的名称
   *
   * @return INPUT上传控件名称
   */
  std::string GetFormFileName() const { return file_name_; }

  /**
   * @brief 获取INPUT控件用户选择的文件名，即客户端的实际文件名
   *
   * @return 客户端的实际文件名
   */
  std::string GetRealFileName() const { return real_file_name_; }

  /**
   * @brief 获取上传到服务器后的文件名
   *
   * @return 服务器端的文件名
   */
  std::string GetServerFileName() const { return server_file_name_; }

  /**
   * @brief 获取上传文件的大小
   *
   * @return 上传文件的大小（字节）
   */
  size_t GetFileSize() const { return size_; }

  /**
   * @brief 判断上传文件是否超过大小限制
   *
   * @return 超过大小返回true，否则返回false
   */
  bool IsOverSize() const { return over_size_; }

protected:
  /**
   * 上传文件的表单file控件名称
   */
  std::string file_name_;

  /**
   * 上传文件的实际名称，客户端的文件名
   */
  std::string real_file_name_;

  /**
   * 上传文件在服务器上的文件名
   */
  std::string server_file_name_;

  /**
   * 上传文件大小（字节）
   */
  size_t size_;

  /**
   * 上传文件是否超过大小限制
   */
  bool over_size_;

  friend class Cgi;
};

/**
 * @brief CGI处理类
 *
 * 主要功能包括：
 *
 * 1. 支持参数解析
 * 2. 支持Cookies处理
 * 3. 支持文件上传，可限制上传文件的数量和大小
 * 4. 上传文件时，可检测文件是否超过限制大小
 * 5. 上传文件时，可检测上传文件数量是否超限
 *
 * 注意事项：
 * 1. 多个文件同时上传时，如果使用相同file控件name，可能无法准确区分上传文件
 * 2. 调用parseCgi从标准输入解析时，如果需要文件上传，必须先调用setUpload设置上传参数
 *
 */
class Cgi {public:
  /**
   * @brief Cgi构造函数
   */
  Cgi();

  /**
   * @brief 析构函数
   */
  virtual ~Cgi();
  /**
   * @brief 环境变量枚举
   */
  enum EnvType {
    kServerSoftware,
    kServerName,
    kGatewayInterface,
    kServerProtocol,
    kServerPort,
    kRequestMethod,
    kPathInfo,
    kPathTranslated,
    kScriptName,
    kHttpCookie,
    kQueryString,
    kRemoteHost,
    kRemoteAddr,
    kAuthType,
    kRemoteUser,
    kRemoteIdent,
    kContentType,
    kContentLength,
    kHttpUserAgent
  };
  /**
   * @brief 设置文件上传参数
   *
   * @param upload_file_prefix 文件名前缀（包含路径），单个文件上传时直接使用该前缀，多个文件上传时会加上"_序号"
   * @param max_upload_files   最大上传文件数量，<0表示无限制
   * @param upload_max_size    每个文件上传的最大大小（字节）
   * @param max_content_length 最大内容长度（字节）
   */
  void SetUpload(const std::string &upload_file_prefix, int max_upload_files = 5,
                 size_t upload_max_size = 1024 * 1024 * 10,
                 size_t max_content_length = 1024 * 1024 * 10);
  /**
   * @brief 从标准输入解析CGI参数
   */
  void ParseCgi();
  /**
   * @brief 从 HTTP请求对象解析CGI参数
   *
   * @param request HTTP请求对象
   */
  void ParseCgi(const HttpRequest& request);
  /**
   * @brief 获取CGI参数的multimap
   *
   * @return CGI参数的multimap容器
   */
  const std::multimap<std::string, std::string> &GetParamMap() const;

  /**
   * @brief 获取CGI环境变量的map
   *
   * @return CGI环境变量的map容器
   */
  std::map<std::string, std::string> GetEnvMap() const { return env_; }
  /**
   * @brief 获取CGI参数的map，将multimap转换为map
   *
   * 如果一个参数名对应多个参数值，只取最后一个值
   *
   * @return CGI参数的map容器
   */
  std::map<std::string, std::string> GetParamMapEx() const;
  /**
   * @brief 获取Cookies的map
   *
   * @return Cookies的map容器
   */
  const std::map<std::string, std::string> &GetCookiesMap() const;
  /**
   * @brief 获取CGI的某个参数值（重载[]运算符）
   *
   * @param name 参数名
   * @return 参数值的引用
   */
  std::string &operator[](const std::string &name);
  /**
   * @brief 获取CGI的某个参数值
   *
   * @param name 参数名
   * @return 参数值
   */
  std::string GetValue(const std::string &name) const;
  /**
   * @brief 获取某个参数名的多个值
   *
   * 用于处理checkbox等控件的值（一个参数名对应多个值）
   *
   * @param name   参数名
   * @param values 输出参数，存储该参数名的所有值
   * @return 参数值的vector容器
   */
  const std::vector<std::string> &GetMultiValue(const std::string &name,
                                                 std::vector<std::string> &values) const;
  /**
   * @brief 获取Cookie值
   *
   * @param name Cookie名称
   * @return Cookie值
   */
  std::string GetCookie(const std::string &name) const;
  /**
   * @brief 设置Cookie值
   *
   * @param name    Cookie名称
   * @param value   Cookie值
   * @param expires 过期时间
   * @param path    Cookie有效路径
   * @param domain  Cookie有效域
   * @param secure  是否安全（SSL时有效）
   * @return Set-Cookie头字符串
   */
  std::string SetCookie(const std::string &name, const std::string &value,
                        const std::string &expires = "", const std::string &path = "/",
                        const std::string &domain = "", bool secure = false);
  /**
   * @brief 判断参数是否为空
   *
   * @return 参数为空返回true，否则返回false
   */
  bool IsParamEmpty() const;
  /**
   * @brief 判断参数是否存在
   *
   * @param name 参数名
   * @return 存在返回true，否则返回false
   */
  bool IsParamExist(const std::string &name) const;
  /**
   * @brief 判断上传文件是否超过大小限制
   *
   * 只要有一个文件超过大小限制，就返回true
   *
   * @return 超过大小返回true，否则返回false
   */
  bool IsUploadOverSize() const;
  /**
   * @brief 判断上传文件是否超过大小限制，并返回超过大小的文件列表
   *
   * @param uploads 输出参数，存储超过大小的文件信息
   * @return 超过大小返回true，否则返回false
   */
  bool IsUploadOverSize(std::vector<CgiUpload> &uploads) const;
  /**
   * @brief 判断是否超过上传文件数量限制
   *
   * @return 超过数量限制返回true，否则返回false
   */
  bool IsOverUploadFiles() const { return over_upload_files_; }
  /**
   * @brief 获取上传文件的数量
   *
   * @return 上传文件的个数
   */
  size_t GetUploadFilesCount() const;
  /**
   * @brief 获取上传文件的详细信息map
   *
   * @return 文件名到文件信息的map容器
   */
  const std::map<std::string, CgiUpload> &GetUploadFilesMap() const;
  /**
   * @brief 获取环境变量值
   *
   * @param env 环境变量枚举值
   * @return 环境变量的值
   */
  std::string GetCgiEnv(int env);
  /**
   * @brief 获取环境变量值
   *
   * @param env 环境变量名称
   * @return 环境变量的值
   */
  std::string GetCgiEnv(const std::string &env);
  /**
   * @brief 设置环境变量值
   *
   * @param name  环境变量名称
   * @param value 环境变量值
   */
  void SetCgiEnv(const std::string &name, const std::string &value);
  /**
   * @brief 生成HTML头的Content-Type字符串
   *
   * @param header 内容类型，默认为"text/html"
   * @return Content-Type头字符串
   */
  static std::string HtmlHeader(const std::string &header = "text/html");
  /**
   * @brief 解码HTTP URL，将%编码的字符还原
   *
   * @param url HTTP请求的URL
   * @return 解码后的字符串
   */
  static std::string DecodeURL(const std::string &url);
  /**
   * @brief 编码URL，将特殊字符转换为%XX形式
   *
   * @param url HTTP请求的URL
   * @return 编码后的URL
   */
  static std::string EncodeURL(const std::string &url);
  /**
   * @brief 将源字符串编码为HTML安全字符串（处理<>"&等字符）
   *
   * @param src          源字符串
   * @param blank_encode 是否对空白字符也编码（空格、\t、\r\n、\n）
   * @return HTML编码后的字符串
   */
  static std::string EncodeHTML(const std::string &src, bool blank_encode = false);
  /**
   * @brief 将源字符串编码为XML安全字符串（处理<>"&'等字符）
   *
   * @param src 源字符串
   * @return XML编码后的字符串
   */
  static std::string EncodeXML(const std::string &src);
protected:
  /**
   * @brief 赋值运算符，禁止拷贝，保证对象不会被意外复制
   */
  Cgi &operator=(const Cgi &cgi);
  /**
   * @brief 获取GET请求的参数
   *
   * @param buffer 输出参数，存储GET请求的QueryString
   */
  void GetGET(std::string &buffer);

  /**
   * @brief 获取POST请求的参数
   *
   * @param buffer 输出参数，存储POST请求的内容
   */
  void GetPOST(std::string &buffer);

  /**
   * @brief 解析文件上传请求
   *
   * @param params 输出参数，存储解析后的参数multimap
   */
  void ParseUpload(std::multimap<std::string, std::string> &params);
  /**
   * @brief 解析multipart/form-data格式的表单数据
   *
   * @param params   输出参数，存储解析后的参数
   * @param boundary 分隔符
   */
  void ParseFormData(std::multimap<std::string, std::string> &params,
                     const std::string &boundary);
  /**
   * @brief 忽略当前行，读取到下一个空行
   */
  void IgnoreLine();
  /**
   * @brief 写入文件
   *
   * @param fp          文件指针
   * @param file_name   文件名
   * @param buffer      要写入的数据
   * @param total_write 已写入的总字节数
   * @return 写入成功返回true，否则返回false
   */
  bool WriteFile(FILE *fp, const std::string &file_name, const std::string &buffer,
                 size_t &total_write);
  /**
   * @brief 解析普通格式的参数（application/x-www-form-urlencoded）
   *
   * @param params 输出参数，存储解析后的参数multimap
   * @param buffer 输入的QueryString
   */
  void ParseNormal(std::multimap<std::string, std::string> &params, const std::string &buffer);
  /**
   * @brief 解析Cookies字符串
   *
   * @param cookies 输出参数，存储解析后的Cookies
   * @param buffer  输入的Cookies字符串
   */
  void ParseCookies(std::map<std::string, std::string> &cookies, const std::string &buffer);
  /**
   * @brief 读取并解析CGI输入的环境变量和数据
   *
   * @param params  输出参数，存储解析后的参数multimap
   * @param cookies 输出参数，存储解析后的Cookies
   */
  void ReadCgiInput(std::multimap<std::string, std::string> &params,
                    std::map<std::string, std::string> &cookies);
protected:
  /**
   * 缓冲区，存储读取的数据
   */
  std::string buffer_;

  /**
   * 字符串输入流
   */
  std::istringstream iss_;

  /**
   * 输入流指针
   */
  std::istream *is_;

  /**
   * 环境变量容器
   */
  std::map<std::string, std::string> env_;

  /**
   * CGI参数容器
   */
  std::multimap<std::string, std::string> params_;

  /**
   * Cookies容器
   */
  std::map<std::string, std::string> cookies_;

  /**
   * 上传文件名前缀
   */
  std::string upload_file_prefix_;

  /**
   * 最大上传文件数量，<0表示无限制
   */
  int max_upload_files_;

  /**
   * 单个文件上传的最大大小
   */
  size_t upload_max_size_;

  /**
   * 是否超过上传文件数量限制
   */
  bool over_upload_files_;

  /**
   * 最大内容长度（Content-Length）
   */
  size_t max_content_length_;

  /**
   * 是否有文件超过大小限制
   */
  bool upload_file_over_size_;

  /**
   * 上传文件信息容器
   */
  std::map<std::string, CgiUpload> upload_files_;
};

} // namespace tinylib

#endif  // TINYLIB_TC_CGI_H_
