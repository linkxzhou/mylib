// CGI / FastCGI Web 应用服务器示例：基于 tinylib::Cgi
//
// 使用方式：编译后作为 CGI 可执行文件部署到支持 CGI 的 Web 服务器（如 nginx
// + fcgiwrap、apache 的 mod_cgi），或通过环境变量手工模拟：
//
//   REQUEST_METHOD=GET QUERY_STRING="name=world" ./cgi_demo
//   REQUEST_METHOD=POST CONTENT_LENGTH=9 ./cgi_demo <<< "name=cgi"
//
// 输出标准 HTTP CGI 响应：以 Content-Type 开头，空行后为 body。

#include "tinylib_cgi.h"

#include <iostream>
#include <string>

int main() {
  tinylib::Cgi cgi;

  try {
    cgi.ParseCgi();
  } catch (const tinylib::CgiException& e) {
    std::cout << tinylib::Cgi::HtmlHeader("text/plain") << "\r\n"
              << "parse error: " << e.what();
    return 0;
  }

  const std::string method = cgi.GetCgiEnv(tinylib::Cgi::kRequestMethod);
  const std::string name = cgi.GetValue("name");

  // 输出 CGI 响应头 + body
  std::cout << tinylib::Cgi::HtmlHeader("text/html; charset=utf-8") << "\r\n"
            << "<html><body>"
            << "<h1>tinylib CGI demo</h1>"
            << "<p>method: " << tinylib::Cgi::EncodeHTML(method) << "</p>"
            << "<p>name: " << tinylib::Cgi::EncodeHTML(name) << "</p>"
            << "</body></html>";
  return 0;
}
