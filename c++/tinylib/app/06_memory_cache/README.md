# 内存数据库 / KV 缓存服务（最小示例）

> 基于 `tinylib::HashMapCompact`，仅使用 tinylib。

## 1. 场景简介
演示在一段堆内存上构造 `HashMapCompact` KV 存储并做 set/get。
生产场景下可把后端存储替换为 `tinylib::Shm` / `tinylib::Mmap` 实现跨进程/持久化。

## 2. 依赖模块
| 头文件 | 说明 |
|---|---|
| `tinylib_hashmap_compact.h` | 紧凑型 KV 存储 |

## 3. 构建与运行
```bash
g++ -std=c++11 -I../.. main.cpp ../../libtinylib.a -o kv_cache
./kv_cache
```

## 4. 已知限制（TODO）
- 未接入 shm/mmap，仅用堆内存；程序退出即丢失数据。
- 未演示过期清理、dump/load 文件、迭代遍历等高级特性。
