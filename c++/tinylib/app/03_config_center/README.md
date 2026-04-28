# 分布式配置中心客户端（本地+远端示例）

> 基于 tinylib 的应用示例骨架。本目录提供一个极简的配置读取与解析示例。

## 1. 场景简介
本示例模拟了一个分布式应用的配置客户端：读取本地 `config.conf`，并使用 `tinylib_config` 模块进行解析。

## 2. 依赖模块
| 头文件 | 说明 |
|---|---|
| `tinylib_config.h` | 配置文件读取与解析 |
| `tinylib_exception.h` | 异常处理 |

## 3. 构建与运行
在当前目录下创建 `config.conf`，运行编译后的程序即可。
```bash
g++ -std=c++11 -I.. -I. main.cpp ../../tinylib_config.cpp ../../tinylib_common.cpp -o config_client
```
