// HTTP API Server 最小示例：基于 tinylib::Socket + HttpRequest/HttpResponse
// 仅使用 tinylib，不引入额外依赖。
//
// 用法：
//   ./02_http_api_server 127.0.0.1 8080
//   curl http://127.0.0.1:8080/hello?name=world
//   curl -X POST -d '{"k":"v"}' http://127.0.0.1:8080/echo

#include "tinylib_exception.h"
#include "tinylib_http.h"
#include "tinylib_socket.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <strings.h>

namespace {

// 策略：循环 Recv 到 "\r\n\r\n" 头结束；若有 Content-Length 继续收 body。
bool ReadHttpRequest(tinylib::Socket& client, std::string& buffer) {
  char chunk[4096];
  size_t hdr_end = std::string::npos;

  while ((hdr_end = buffer.find("\r\n\r\n")) == std::string::npos) {
    int n = client.Recv(chunk, sizeof(chunk), 0);
    if (n <= 0) return false;
    buffer.append(chunk, n);
    if (buffer.size() > 1 * 1024 * 1024) return false;
  }

  size_t content_length = 0;
  {
    std::string head = buffer.substr(0, hdr_end);
    for (size_t i = 0; i + 15 <= head.size(); ++i) {
      if (strncasecmp(head.c_str() + i, "Content-Length:", 15) == 0) {
        size_t p = i + 15;
        while (p < head.size() && (head[p] == ' ' || head[p] == '\t')) ++p;
        content_length = static_cast<size_t>(std::atol(head.c_str() + p));
        break;
      }
    }
  }

  const size_t body_start = hdr_end + 4;
  while (buffer.size() - body_start < content_length) {
    int n = client.Recv(chunk, sizeof(chunk), 0);
    if (n <= 0) return false;
    buffer.append(chunk, n);
    if (buffer.size() > 8 * 1024 * 1024) return false;
  }
  return true;
}

tinylib::HttpResponse Handle(const tinylib::HttpRequest& req) {
  tinylib::HttpResponse resp;
  resp.SetServer("tinylib-http/0.1");
  resp.SetContentType("application/json; charset=utf-8");

  const std::string path = req.GetRequestUrl();

  if (req.IsGET() && path == "/hello") {
    std::ostringstream oss;
    oss << "{\"msg\":\"hello\",\"query\":\"" << req.GetRequestParam() << "\"}";
    resp.SetResponse(200, "OK", oss.str());
    return resp;
  }

  if (req.IsPOST() && path == "/echo") {
    const std::string body = req.GetContent();
    std::ostringstream oss;
    oss << "{\"echo\":" << (body.empty() ? "\"\"" : body) << "}";
    resp.SetResponse(200, "OK", oss.str());
    return resp;
  }

  resp.SetResponse(404, "Not Found", "{\"error\":\"not found\"}");
  return resp;
}

void ServeOne(tinylib::Socket& client) {
  std::string req_buf;
  if (!ReadHttpRequest(client, req_buf)) {
    return;
  }

  tinylib::HttpRequest req;
  try {
    req.Decode(req_buf);
  } catch (const tinylib::HttpException& e) {
    tinylib::HttpResponse bad;
    bad.SetResponse(400, "Bad Request",
                    std::string("{\"error\":\"") + e.what() + "\"}");
    std::string out = bad.Encode();
    client.Send(out.data(), out.size(), 0);
    return;
  }

  tinylib::HttpResponse resp = Handle(req);
  const std::string out = resp.Encode();
  size_t sent = 0;
  while (sent < out.size()) {
    int n = client.Send(out.data() + sent, out.size() - sent, 0);
    if (n <= 0) break;
    sent += static_cast<size_t>(n);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "Usage: " << argv[0] << " <bind_ip> <port>\n";
    return 1;
  }
  const std::string ip = argv[1];
  const int port = std::atoi(argv[2]);

  try {
    tinylib::Socket listen_sock;
    listen_sock.CreateSocket(SOCK_STREAM, AF_INET);
    int reuse = 1;
    listen_sock.SetSockOpt(SO_REUSEADDR, &reuse, sizeof(reuse));
    listen_sock.Bind(ip, port);
    listen_sock.Listen(128);

    std::cout << "[http] listening on " << ip << ":" << port << "\n";

    while (true) {
      tinylib::Socket client;
      struct sockaddr_in addr;
      socklen_t len = sizeof(addr);
      int fd = listen_sock.Accept(
          client, reinterpret_cast<struct sockaddr*>(&addr), len);
      if (fd < 0) continue;
      try {
        ServeOne(client);
      } catch (const std::exception& e) {
        std::cerr << "[http] handler error: " << e.what() << "\n";
      }
      client.Close();
    }
  } catch (const tinylib::Exception& e) {
    std::cerr << "[http] fatal: " << e.what() << " (" << e.GetErrorCode() << ")\n";
    return 2;
  }
  return 0;
}
