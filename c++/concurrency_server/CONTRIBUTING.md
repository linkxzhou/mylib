# 贡献指南

欢迎为本项目添加新的并发模型！

## 步骤
1. 在 `servers/` 目录下新建 `xxx_server.h`。
2. 继承 `AcceptorServer` 或 `DispatcherServer`。
3. 在文件末尾使用 `REGISTER_SERVER("model_name", ModelName)` 宏进行注册。
4. 在 `main.cpp` 中 include 新的头文件。
5. 运行 `make test-all` 验证新模型。
