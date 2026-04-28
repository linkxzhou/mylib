# 文件同步 / 分发服务

> 基于 tinylib 的应用示例骨架。

## 1. 场景简介
利用 `tinylib::Mmap` 将大文件映射至内存，实现高性能的文件读取与同步处理基础。

## 2. 依赖模块
| 头文件 | 说明 |
|---|---|
| `tinylib_mmap.h` | 文件内存映射封装 |
| `tinylib_logger.h` | 日志记录 |

## 3. 构建与运行
```bash
g++ -std=c++11 -I.. -I. main.cpp -o file_sync_demo
```
