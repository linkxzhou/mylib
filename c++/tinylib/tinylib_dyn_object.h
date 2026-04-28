#ifndef TINYLIB_TC_DYN_OBJECT_H_
#define TINYLIB_TC_DYN_OBJECT_H_

#include <iostream>
#include <memory>

namespace tinylib {

// 前向声明
class DynamicObject;
struct RuntimeClass;

/**
 * @brief 运行时类信息结构体
 * 
 * 该结构体用于存储类的运行时信息，包括类名、大小、创建函数等。
 * 支持动态创建对象和类型检查功能。
 * 
 * 注意事项：
 * - 所有派生类都需要注册到全局链表中
 * - 类名必须是唯一的字符串标识符
 * - 创建函数指针可以为nullptr（表示抽象类）
 */
struct RuntimeClass {
  const char* class_name_;           // 类名
  int object_size_;                  // 对象大小
  DynamicObject* (*create_object_)(); // 创建对象的函数指针
  RuntimeClass* base_class_;         // 基类运行时信息
  RuntimeClass* next_class_;         // 链表中下一个类

  static RuntimeClass* first_class_; // 全局类链表头指针

  /**
   * @brief 创建对象实例
   * @return 创建的对象指针，失败返回nullptr
   */
  DynamicObject* CreateObject();

  /**
   * @brief 根据类名查找运行时类信息
   * @param class_name 要查找的类名
   * @return 找到的运行时类信息，未找到返回nullptr
   */
  static RuntimeClass* Load(const char* class_name);
};

/**
 * @brief 运行时类初始化辅助结构体
 * 
 * 用于在程序启动时自动注册类到全局链表中。
 * 通过静态对象的构造函数实现自动注册。
 */
struct RuntimeClassInit {
  explicit RuntimeClassInit(RuntimeClass* new_class) {
    new_class->next_class_ = RuntimeClass::first_class_;
    RuntimeClass::first_class_ = new_class;
  }
};

/**
 * @brief 动态对象基类
 * 
 * 提供运行时类型信息和动态创建功能的基类。
 * 所有需要动态创建的类都应该继承自此类。
 * 
 * 功能特性：
 * - 运行时类型识别（RTTI）
 * - 动态对象创建
 * - 类型安全检查
 * 
 * 使用注意事项：
 * - 派生类需要使用DECLARE_DYNCREATE和IMPLEMENT_DYNCREATE宏
 * - 禁止拷贝构造和赋值操作
 * - 虚析构函数确保正确的多态销毁
 */
class DynamicObject {
 public:
  DynamicObject() = default;
  virtual ~DynamicObject() = default;

  /**
   * @brief 获取对象的运行时类信息
   * @return 运行时类信息指针
   */
  virtual RuntimeClass* GetRuntimeClass() const;

  /**
   * @brief 检查对象是否为指定类型或其派生类型
   * @param runtime_class 要检查的类型信息
   * @return true表示是指定类型或其派生类型，false表示不是
   */
  bool IsKindOf(const RuntimeClass* runtime_class) const;

 private:
  // 禁止拷贝构造和赋值操作
  DynamicObject(const DynamicObject& other) = delete;
  DynamicObject& operator=(const DynamicObject& other) = delete;

 public:
  static RuntimeClass class_dynamic_object_;
};

// 宏定义：获取类的运行时信息
#define RUNTIME_CLASS(class_name) \
  (reinterpret_cast<RuntimeClass*>(&class_name::class_##class_name##_))

// 宏定义：在类声明中声明动态创建支持
#define DECLARE_DYNCREATE(class_name) \
 public: \
  static RuntimeClass class_##class_name##_; \
  RuntimeClass* GetRuntimeClass() const override; \
  static DynamicObject* CreateObject();

// 宏定义：实现动态创建功能
#define IMPLEMENT_DYNCREATE(class_name, base_class_name) \
  DynamicObject* class_name::CreateObject() { \
    return new class_name; \
  } \
  RuntimeClass class_name::class_##class_name##_ = { \
      #class_name, \
      sizeof(class_name), \
      &class_name::CreateObject, \
      RUNTIME_CLASS(base_class_name), \
      nullptr \
  }; \
  static RuntimeClassInit init_##class_name##_(&class_name::class_##class_name##_); \
  RuntimeClass* class_name::GetRuntimeClass() const { \
    return RUNTIME_CLASS(class_name); \
  }

// 宏定义：根据类名动态创建对象
#define CREATE_DYNAMIC_OBJECT(class_name) \
  (RuntimeClass::Load(class_name) == nullptr \
       ? nullptr \
       : RuntimeClass::Load(class_name)->CreateObject())

}  // namespace tinylib

#endif  // TINYLIB_TC_DYN_OBJECT_H_
