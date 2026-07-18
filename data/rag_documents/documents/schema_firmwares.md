# 表结构: firmwares

## 描述
无描述

## 字段定义
- id (int)[11]
- version (varchar)[50]
- build_number (varchar)[30]
- type (tinyint)[1]
- release_date (datetime)
- ota_url (text)
- ipsw_url (text)
- file_size (varchar)[20]
- is_signed (tinyint)[1]
- security_content (text)
- changelog (text)
- created_at (timestamp)
- updated_at (timestamp)

## 数据统计
- 总行数: 804
- 总列数: 13
