#include "tinylib_dyn_object.h"
#include <cstring>

namespace tinylib {

// ================================ RuntimeClass 实现 ================================

// 全局类链表头指针初始化
RuntimeClass* RuntimeClass::first_class_ = nullptr;

DynamicObject* RuntimeClass::CreateObject() {
  // 检查创建函数是否存在
  if (create_object_ == nullptr) {
    return nullptr;
  }

  // 调用创建函数并返回对象
  DynamicObject* object = (*create_object_)();
  return object;
}

RuntimeClass* RuntimeClass::Load(const char* class_name) {
  // 参数有效性检查
  if (class_name == nullptr) {
    return nullptr;
  }

  // 遍历全局类链表查找指定类名
  RuntimeClass* current_class = first_class_;
  while (current_class != nullptr) {
    if (std::strcmp(class_name, current_class->class_name_) == 0) {
      return current_class;
    }
    current_class = current_class->next_class_;
  }

  // 未找到指定类
  return nullptr;
}

// ================================ DynamicObject 实现 ================================

// DynamicObject基类的运行时类信息
RuntimeClass DynamicObject::class_dynamic_object_ = {
    "DynamicObject",           // 类名
    sizeof(DynamicObject),     // 对象大小
    nullptr,                   // 创建函数（基类为抽象类，不能直接创建）
    nullptr,                   // 基类信息（基类没有父类）
    nullptr                    // 下一个类指针
};

// 自动注册DynamicObject到全局类链表
static RuntimeClassInit init_dynamic_object_(&DynamicObject::class_dynamic_object_);

RuntimeClass* DynamicObject::GetRuntimeClass() const {
  return &DynamicObject::class_dynamic_object_;
}

bool DynamicObject::IsKindOf(const RuntimeClass* runtime_class) const {
  // 参数有效性检查
  if (runtime_class == nullptr) {
    return false;
  }

  // 从当前类开始，沿着继承链向上查找
  RuntimeClass* current_class = GetRuntimeClass();
  while (current_class != nullptr) {
    // 找到匹配的类型
    if (current_class == runtime_class) {
      return true;
    }
    // 继续查找父类
    current_class = current_class->base_class_;
  }

  // 未找到匹配的类型
  return false;
}

}  // namespace tinylib
