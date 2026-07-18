# 表结构: tools

## 描述
无描述

## 字段定义
- id (int)[11]
- name (varchar)[100]
- version (varchar)[20]
- developer (varchar)[100]
- category_id (int)[11]
- subcategory_id (int)[11]
- supported_ios_min (varchar)[20]
- supported_ios_max (varchar)[20]
- supported_chips (text)
- download_url (text)
- official_url (varchar)[255]
- guide_url (text)
- description (text)
- icon_url (varchar)[255]
- screenshot_urls (text)
- is_active (tinyint)[1]
- risk_level (enum)
- tags (text)
- extra_data (text)
- created_at (timestamp)
- updated_at (timestamp)
- tools_ibfk_1 (FOREIGN)
- tools_ibfk_2 (FOREIGN)

## 数据统计
- 总行数: 8
- 总列数: 23
