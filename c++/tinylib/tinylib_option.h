#ifndef TINYLIB_OPTION_H
#define TINYLIB_OPTION_H

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件实现了命令行参数解析器，用于解析程序的命令行参数。
// 支持长选项（--name=value）和单独参数的解析。
//
// 主要功能：
// 1. 解析命令行参数（argc, argv）
// 2. 支持长选项格式（--name=value）
// 3. 支持无值选项（--flag）
// 4. 支持单独参数（非选项参数）
// 5. 提供参数存在性检查
// 6. 提供参数值获取
//
// 使用注意事项：
// 1. 长选项必须以"--"开头
// 2. 选项格式为"--name=value"或"--name"
// 3. 不以"--"开头的参数作为单独参数处理
// 4. 调用Decode()解析参数后才能使用其他方法
// 5. 不存在的参数GetValue()返回空字符串
// 6. HasParam()用于检查参数是否存在
// 7. GetSingle()获取所有非选项参数

#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace tinylib {

class Option {
public:
  Option() {}

  void Decode(int argc, char* argv[]) {
    params_.clear();
    single_params_.clear();

    std::vector<std::string> args;
    for (int i = 1; i < argc; i++) {
      args.push_back(argv[i]);
    }

    for (size_t i = 0; i < args.size(); i++) {
      if (args[i].length() > 2 && args[i].substr(0, 2) == "--") {
        Parse(args[i]);
      } else {
        single_params_.push_back(args[i]);
      }
    }
  }

  bool HasParam(const std::string& name) const {
    return params_.find(name) != params_.end();
  }

  std::string GetValue(const std::string& name) const {
    auto it = params_.find(name);
    if (it != params_.end()) {
      return it->second;
    }
    return "";
  }

  const std::map<std::string, std::string>& GetMulti() const { return params_; }

  const std::vector<std::string>& GetSingle() const { return single_params_; }

private:
  void Parse(const std::string& arg) {
    std::string::size_type pos = arg.find('=');
    if (pos != std::string::npos) {
      params_[arg.substr(2, pos - 2)] = arg.substr(pos + 1);
    } else {
      params_[arg.substr(2)] = "";
    }
  }

private:
  std::map<std::string, std::string> params_;
  std::vector<std::string> single_params_;
};

using Q_Option = Option;

} // namespace tinylib

#endif // TINYLIB_OPTION_H
