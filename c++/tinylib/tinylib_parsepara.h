#ifndef TINYLIB_TC_PARSEPARA_H
#define TINYLIB_TC_PARSEPARA_H

// Copyright (c) 2025 tinylib
// 
// 文件功能：
// 本文件提供了name=value格式的参数解析器。
// 用于解析和生成类似HTTP查询字符串的参数格式。
//
// 主要功能：
// 1. 解析name=value&name1=value1格式的字符串
// 2. 将参数存储为map结构
// 3. 支持URL编码/解码（%XX格式）
// 4. 支持参数的增删改查
// 5. 支持参数遍历
//
// 使用注意事项：
// 1. 与标准CGI参数解析略有不同，不处理空格和+号的转换
// 2. 线程不安全，多线程环境需要外部同步
// 3. 支持操作符重载，使用更加方便
// 4. 参数名和值都会进行URL编解码
// 5. 支持参数合并（operator+和operator+=）

#include <map>
#include <string>
namespace tinylib {

/**
 * @brief 参数解析器类
 * 
 * 提供name=value&name1=value1格式的参数解析和生成功能。
 * 可以与map结构相互转换，但与标准CGI参数解析略有不同。
 * 
 * 与标准CGI的区别：不处理空格和+号的转换，线程不安全。
 */
class ParseParam {
 public:
  /**
   * @brief 默认构造函数
   */
  ParseParam() = default;

  /**
   * @brief 构造函数
   * @param param name=value&name=value字符串
   */
  explicit ParseParam(const std::string& param);

  /**
   * @brief 拷贝构造函数
   * @param param_map 参数映射表
   */
  explicit ParseParam(const std::map<std::string, std::string>& param_map);

  /**
   * @brief 拷贝构造函数
   * @param other 另一个ParseParam对象
   */
  ParseParam(const ParseParam& other);

  /**
   * @brief 赋值运算符
   * @param other 另一个ParseParam对象
   * @return 当前对象的引用
   */
  ParseParam& operator=(const ParseParam& other);

  /**
   * @brief 相等比较运算符
   * @param other 另一个ParseParam对象
   * @return 是否相等
   */
  bool operator==(const ParseParam& other) const;

  /**
   * @brief 加法运算符（合并参数）
   * @param other 另一个ParseParam对象
   * @return 合并后的新对象
   */
  ParseParam operator+(const ParseParam& other) const;

  /**
   * @brief 加等运算符（合并参数到当前对象）
   * @param other 另一个ParseParam对象
   * @return 当前对象的引用
   */
  ParseParam& operator+=(const ParseParam& other);

  /**
   * @brief 析构函数
   */
  ~ParseParam() = default;

  /**
   * @brief 遍历函数类型定义
   * @param param_name 参数名
   * @param param_value 参数值
   * @param user_data 用户数据指针
   * @return 处理结果
   */
  using TraverseFunc = int (*)(const std::string& param_name, 
                               const std::string& param_value, 
                               void* user_data);

  /**
   * @brief 下标运算符，获取参数值
   * @param name 参数名
   * @return 参数值的引用
   */
  std::string& operator[](const std::string& name);

  /**
   * @brief 从字符串加载参数
   * @param param 参数字符串
   */
  void Load(const std::string& param);

  /**
   * @brief 从map加载参数
   * @param param_map 参数映射表
   */
  void Load(const std::map<std::string, std::string>& param_map);

  /**
   * @brief 转换为字符串
   * @return 参数字符串
   */
  std::string ToString() const;

  /**
   * @brief 获取参数值
   * @param name 参数名
   * @return 参数值
   */
  std::string GetValue(const std::string& name) const;

  /**
   * @brief 设置参数值
   * @param name 参数名
   * @param value 参数值
   */
  void SetValue(const std::string& name, const std::string& value);

  /**
   * @brief 清空所有参数
   */
  void Clear();

  /**
   * @brief 获取参数映射表（可修改）
   * @return 参数映射表的引用
   */
  std::map<std::string, std::string>& ToMap();

  /**
   * @brief 获取参数映射表（只读）
   * @return 参数映射表的常量引用
   */
  const std::map<std::string, std::string>& ToMap() const;

  /**
   * @brief 遍历所有参数
   * @param func 遍历函数
   * @param user_data 用户数据指针
   */
  void Traverse(TraverseFunc func, void* user_data);

  /**
   * @brief 解码字符串，%XX转换为字符，遵循HTTP协议的编码
   * @param param 待解码字符串
   * @return 解码后的字符串
   */
  static std::string DecodeString(const std::string& param);

  /**
   * @brief 编码字符串，特殊字符转换为%XX，
   *        遵循HTTP协议的编码（除了对空格=>+的额外处理）
   * @param param 待编码字符串
   * @return 编码后的字符串
   */
  static std::string EncodeString(const std::string& param);

 protected:
  /**
   * @brief 字符串转换为map
   * @param param 参数字符串
   * @param param_map 输出的参数映射表
   */
  void DecodeMap(const std::string& param, 
                 std::map<std::string, std::string>& param_map) const;

  /**
   * @brief map转换为字符串
   * @param param_map 参数映射表
   * @return 转换后的字符串
   */
  std::string EncodeMap(const std::map<std::string, std::string>& param_map) const;

  /**
   * @brief "%xx" 转换为字符
   * @param hex_str %xx字符串（两个十六进制字符）
   * @return 转换后的字符
   */
  static char HexToChar(const std::string& hex_str);

 private:
  std::map<std::string, std::string> param_map_;  // 参数映射表
};

} // namespace tinylib
#endif /*_Q_PARSEPARA_H*/
