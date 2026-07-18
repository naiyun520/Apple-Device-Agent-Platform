# 表结构: subcategories

## 描述
无描述

## 字段定义
- id (int)[11]
- category_id (int)[11]
- name (varchar)[50]
- code (varchar)[50]
- sort_order (int)[11]
- description (text)
- is_active (tinyint)[1]
- created_at (timestamp)
- updated_at (timestamp)
- subcategories_ibfk_1 (FOREIGN)

## 数据统计
- 总行数: 25
- 总列数: 10
