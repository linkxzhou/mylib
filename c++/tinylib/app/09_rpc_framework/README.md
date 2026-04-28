# 二进制协议 RPC 框架（轻量版）

> 基于 tinylib 的应用示例骨架。

## 1. 场景简介
利用 `tinylib_pack` 实现基于长度前缀的简单二进制序列化协议，模拟 RPC 调用的请求封包与响应解包。

## 2. 依赖模块
| 头文件 | 说明 |
|---|---|
| `tinylib_pack.h` | 长度前缀二进制序列化 |
| `tinylib_socket.h` | 通信传输层 |

## 3. 构建与运行
```bash
g++ -std=c++11 -I.. -I. main.cpp ../../tinylib_socket.cpp -o rpc_demo
```
