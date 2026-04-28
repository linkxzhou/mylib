# Contributing

## 构建

首选 Bazel 9 + Bzlmod：

```bash
bazel test //common/tests:all
bazel build //...
```

## 代码风格

- 使用 `.clang-format` 格式化 C/C++ 代码。
- 4 空格缩进，列宽 100。
- BUILD 文件必须显式加载 `@rules_cc//cc:defs.bzl` 中的规则。

## 依赖规范

- 不允许在 `copts` 或 `includes` 中写 `/opt/homebrew/include` 等绝对 include 路径。
- 系统库通过 `new_local_repository` + `cc_import` 暴露。
- 可选或平台受限框架使用 `select()` 与 `target_compatible_with`，避免阻断 `bazel build //...`。

## 测试要求

- 修改 `common/` 后必须运行 `bazel test //common/tests:all`。
- 修改任一框架后必须运行对应 `bazel build`，并回归已稳定的 6 个基础目标。
