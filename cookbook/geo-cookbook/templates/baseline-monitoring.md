# 基线监测 CSV 复制模板

本文件是 CSV 文本模板说明，不是一次真实测量。复制代码块保存为 UTF-8 的 baseline.csv；一行代表一次回答尝试，不代表一个引用。多个引用放独立引文表（attempt_id、URL、所附论断、支持/不支持/待审）。不包含任何真实用户数据。

```csv
attempt_id,query_id,query_version,observed_at_shanghai,platform,surface,model_visible,search_enabled,language,region,session_state,phase,page_version,outcome,ai_answer,brand_mentioned,target_cited,citation_review,answer_file,notes
A001,Q001,v1,2026-11-08T07:00:00+08:00,待填写,consumer_web,unknown,yes,zh-CN,待填写,fresh,baseline,v0,not_run,,,,,,虚构示例未执行
```

## 字段约束
- observed_at_shanghai：ISO 8601、+08:00；platform 与 surface 必须区分 UI、API、搜索模式。
- unknown 表示界面没有披露模型，不猜版本；session_state 记录账户/历史条件但不保存身份秘密。
- outcome：success / timeout / error / refused / not_run；ai_answer：yes/no/unknown；未触发 AI 不算工具错误。
- brand_mentioned、target_cited：yes/no/unknown；引用必须有可解析目标 URL，导航链接单列备注。
- citation_review：supported / unsupported / mixed / pending / not_applicable。
- answer_file：本地原始回答或截图的相对路径。失败、拒答与空答案都保留。
- phase：baseline / treatment / control；page_version 对应页面快照或版本，不使用凭空推测的发布时间。

## 计算与 QA
先统计全部尝试、success、AI 未触发、timeout/refused；再算成功回答中的引用命中率。unknown 不可当 no，单列缺失率。相同题目重复 3 次不是 3 个独立用户。按平台/入口/题版本/阶段分组，不直接混算。

用任何表格软件导入前，对外部原始文本中以 =、+、-、@ 开头的字段按文本导入，防止 CSV 公式注入。上例日期是虚构记录，不能汇入真实基线。第 7 章给出指标分母与解释。
