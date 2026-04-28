#ifndef TINYLIB_FILE_H_
#define TINYLIB_FILE_H_

// Copyright (c) 2025 tinylib
//
// 文件功能：
// 本文件提供文件操作工具类，包括文件读写、目录操作、路径处理等功能。
//
// 主要功能：
// 1. 文件读取和写入
// 2. 目录创建和遍历
// 3. 路径解析和处理
// 4. 文件属性查询和设置
// 5. 文件复制和删除
//
// 使用注意事项：
// 1. 所有方法都是静态方法，无需创建对象
// 2. 路径操作支持绝对路径和相对路径
// 3. 目录操作会自动处理递归创建
// 4. 文件操作会自动处理错误情况

#include "tinylib_common.h"
#include "tinylib_exception.h"

#include <dirent.h>
#include <fnmatch.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <mach-o/dyld.h>  // _NSGetExecutablePath
#endif

namespace tinylib {

/**
 * @brief 文件操作异常类
 */
struct FileException : public Exception {
  explicit FileException(const std::string& buffer) : Exception(buffer) {}
  FileException(const std::string& buffer, int err) : Exception(buffer, err) {}
  ~FileException() noexcept {}
};

/**
 * @brief 文件操作工具类
 *
 * 提供各种文件和目录操作的静态方法。
 */
class File {
public:
  /**
   * @brief 文件选择回调函数类型
   * @return 1表示选中，0表示不选中
   */
  using FileSelectFunc = int (*)(const dirent*);

  /**
   * @brief 获取文件大小
   * @param full_file_name 文件全路径
   * @return 文件大小，如果文件不存在返回-1
   */
  static std::ifstream::pos_type GetFileSize(const std::string& full_file_name);

  /**
   * @brief 判断是否为绝对路径
   * @param full_file_name 文件全路径
   * @return true表示绝对路径
   */
  static bool IsAbsolute(const std::string& full_file_name);

  /**
   * @brief 判断文件是否存在
   * @param full_file_name 文件全路径
   * @param file_type 文件类型，默认S_IFREG（普通文件）
   * @return true表示存在
   */
  static bool IsFileExist(const std::string& full_file_name,
                          mode_t file_type = S_IFREG);

  /**
   * @brief 判断文件是否存在（扩展版本）
   * @param full_file_name 文件全路径
   * @param file_type 文件类型
   * @return true表示存在
   */
  static bool IsFileExistEx(const std::string& full_file_name,
                            mode_t file_type = S_IFREG);

  /**
   * @brief 简化目录路径
   * @param path 目录路径
   * @return 规范化的目录路径
   */
  static std::string SimplifyDirectory(const std::string& path);

  /**
   * @brief 创建目录
   * @param directory_path 目录路径
   * @param flag 权限标志
   * @return true表示成功
   */
  static bool MakeDir(const std::string& directory_path,
                      mode_t flag = S_IRUSR | S_IWUSR | S_IXUSR | S_IRGRP |
                                    S_IXGRP | S_IROTH | S_IXOTH);

  /**
   * @brief 递归创建目录
   * @param directory_path 目录路径
   * @param flag 权限标志
   * @return true表示成功
   */
  static bool MakeDirRecursive(const std::string& directory_path,
                               mode_t flag = S_IRUSR | S_IWUSR | S_IXUSR |
                                             S_IRGRP | S_IXGRP | S_IROTH |
                                             S_IXOTH);

  /**
   * @brief 设置文件可执行属性
   * @param full_file_name 文件全路径
   * @param can_executable true表示设置为可执行
   * @return 0表示成功
   */
  static int SetExecutable(const std::string& full_file_name, bool can_executable);

  /**
   * @brief 判断文件是否可执行
   * @param full_file_name 文件全路径
   * @return true表示可执行
   */
  static bool CanExecutable(const std::string& full_file_name);

  /**
   * @brief 删除文件或目录
   * @param full_file_name 文件或目录全路径
   * @param recursive 是否递归删除
   * @return 0表示成功
   */
  static int RemoveFile(const std::string& full_file_name, bool recursive);

  /**
   * @brief 读取文件内容到字符串
   * @param full_file_name 文件全路径
   * @return 文件内容
   */
  static std::string LoadToString(const std::string& full_file_name);

  /**
   * @brief 将字符串保存到文件
   * @param full_file_name 文件全路径
   * @param file_data 文件内容
   */
  static void SaveToFile(const std::string& full_file_name,
                         const std::string& file_data);

  /**
   * @brief 将数据保存到文件
   * @param full_file_name 文件全路径
   * @param file_data 数据指针
   * @param length 数据长度
   * @return 0表示成功，-1表示失败
   */
  static int SaveToFile(const std::string& full_file_name,
                        const char* file_data, size_t length);

  /**
   * @brief 获取当前可执行文件路径
   * @return 可执行文件全路径
   */
  static std::string GetExePath();

  /**
   * @brief 提取文件名
   * @param full_file_name 文件全路径
   * @return 文件名
   */
  static std::string ExtractFileName(const std::string& full_file_name);

  /**
   * @brief 提取文件路径
   * @param full_file_name 文件全路径
   * @return 文件路径
   */
  static std::string ExtractFilePath(const std::string& full_file_name);

  /**
   * @brief 提取文件扩展名
   * @param full_file_name 文件全路径
   * @return 扩展名
   */
  static std::string ExtractFileExt(const std::string& full_file_name);

  /**
   * @brief 移除文件扩展名
   * @param full_file_name 文件全路径
   * @return 不带扩展名的文件路径
   */
  static std::string ExcludeFileExt(const std::string& full_file_name);

  /**
   * @brief 替换文件扩展名
   * @param full_file_name 文件全路径
   * @param ext 新扩展名
   * @return 替换后的文件路径
   */
  static std::string ReplaceFileExt(const std::string& full_file_name,
                                    const std::string& ext);

  /**
   * @brief 从URL中提取文件路径
   * @param url URL字符串
   * @return 文件路径
   */
  static std::string ExtractUrlFilePath(const std::string& url);

  /**
   * @brief 扫描目录
   * @param file_path 目录路径
   * @param match_files 匹配的文件列表（输出）
   * @param select_func 文件选择函数
   * @param max_size 最大文件数
   * @return 文件数量
   */
  static size_t ScanDir(const std::string& file_path,
                        std::vector<std::string>& match_files,
                        FileSelectFunc select_func = nullptr,
                        int max_size = 0);

  /**
   * @brief 列出目录内容
   * @param path 目录路径
   * @param files 文件列表（输出）
   * @param recursive 是否递归
   */
  static void ListDirectory(const std::string& path,
                            std::vector<std::string>& files,
                            bool recursive);

  /**
   * @brief 复制文件
   * @param exist_file 源文件路径
   * @param new_file 目标文件路径
   * @param remove 是否先删除目标文件
   */
  static void CopyFile(const std::string& exist_file,
                       const std::string& new_file,
                       bool remove = false);
};

// Compatibility aliases for legacy code

} // namespace tinylib
#endif
