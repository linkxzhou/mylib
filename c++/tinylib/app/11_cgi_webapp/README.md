# CGI / FastCGI Web 应用（最小示例）

> 基于 `tinylib::Cgi`，仅使用 tinylib。

## 1. 场景简介
编译后作为一个 CGI 可执行文件，读取 `REQUEST_METHOD` / `QUERY_STRING` / stdin，
解析参数后输出 HTTP CGI 响应。可挂接到任何支持 CGI 的 Web 服务器下运行。

## 2. 依赖模块
| 头文件 | 说明 |
|---|---|
| `tinylib_cgi.h` | CGI 参数/Cookie/上传解析 |

## 3. 构建与运行
```bash
g++ -std=c++11 -I../.. main.cpp ../../libtinylib.a -o cgi_demo

# 本地模拟 GET
REQUEST_METHOD=GET QUERY_STRING="name=world" ./cgi_demo

# 本地模拟 POST
REQUEST_METHOD=POST CONTENT_LENGTH=9 ./cgi_demo <<< "name=cgi"
```

## 4. 已知限制（TODO）
- 本示例没有包含 FastCGI 协议实现；只支持经典 CGI（每请求一进程）。
- 文件上传未演示（`tinylib::Cgi::SetUpload` 接口已具备，可按需扩展）。
