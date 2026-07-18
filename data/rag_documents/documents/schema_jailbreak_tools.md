# 表结构: jailbreak_tools

## 描述
无描述

## 字段定义
- id (int)[11]
- name (varchar)[100]
- version (varchar)[20]
- developer (varchar)[100]
- type (enum)
- supported_ios_min (varchar)[20]
- supported_ios_max (varchar)[20]
- supported_chips (text)
- download_url (text)
- official_url (varchar)[255]
- guide_url (text)
- description (text)
- is_active (tinyint)[1]
- risk_level (enum)
- created_at (timestamp)
- updated_at (timestamp)

## 数据统计
- 总行数: 10
- 总列数: 16
