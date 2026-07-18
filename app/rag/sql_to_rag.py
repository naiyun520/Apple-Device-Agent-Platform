"""
SQL to RAG Converter
Converts MySQL dump SQL file into RAG knowledge base
"""

import re
import json
from typing import List, Dict, Any, Optional
from pathlib import Path
from dataclasses import dataclass, field


@dataclass
class TableSchema:
    """Table schema information"""
    name: str
    columns: List[Dict[str, str]] = field(default_factory=list)
    comment: str = ""
    data: List[tuple] = field(default_factory=list)


class SQLParser:
    """Parse MySQL dump SQL file"""

    def __init__(self, sql_file_path: str):
        self.sql_file_path = sql_file_path
        self.tables: Dict[str, TableSchema] = {}

    def parse(self) -> Dict[str, TableSchema]:
        """Parse the SQL file and extract table schemas and data"""
        with open(self.sql_file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Split into table blocks
        table_blocks = re.split(r'--\s*Table structure for table', content)

        for block in table_blocks[1:]:  # Skip first block (header)
            self._parse_table_block(block)

        return self.tables

    def _parse_table_block(self, block: str):
        """Parse a single table block"""
        # Extract table name from CREATE TABLE statement
        create_match = re.search(
            r"CREATE TABLE\s+`(\w+)`\s*\((.*?)\)\s*(?:ENGINE|;).*?(?:COMMENT\s*=\s*'([^']*)')?",
            block,
            re.DOTALL
        )

        if not create_match:
            # Fallback: try to get table name from DROP TABLE
            drop_match = re.search(r"DROP TABLE IF EXISTS\s+`(\w+)`", block)
            if not drop_match:
                return
            table_name = drop_match.group(1)
            columns = []
            comment = ""
        else:
            table_name = create_match.group(1)
            columns_str = create_match.group(2)
            comment = create_match.group(3) or ""

            # Parse columns
            columns = self._parse_columns(columns_str)

        # Extract INSERT data
        data = self._parse_insert_data(block, table_name)

        self.tables[table_name] = TableSchema(
            name=table_name,
            columns=columns,
            comment=comment,
            data=data
        )

    def _parse_columns(self, columns_str: str) -> List[Dict[str, str]]:
        """Parse column definitions"""
        columns = []
        lines = columns_str.split('\n')

        for line in lines:
            line = line.strip()
            if not line or line.startswith('PRIMARY') or line.startswith('KEY') or line.startswith('UNIQUE'):
                continue

            # Match column definition
            col_match = re.search(r"`(\w+)`\s+(\w+)(?:\((\d+)\))?(?:.*?COMMENT\s*=\s*'([^']*)')?", line)
            if col_match:
                columns.append({
                    'name': col_match.group(1),
                    'type': col_match.group(2),
                    'size': col_match.group(3),
                    'comment': col_match.group(4) or ''
                })

        return columns

    def _parse_insert_data(self, block: str, table_name: str) -> List[tuple]:
        """Parse INSERT INTO statements"""
        data = []

        # Find INSERT statements
        insert_pattern = rf"INSERT\s+INTO\s+`{table_name}`.*?VALUES\s*(.*?);"
        insert_match = re.search(insert_pattern, block, re.DOTALL | re.IGNORECASE)

        if insert_match:
            values_str = insert_match.group(1)
            # Parse individual value tuples
            tuple_pattern = r'\(([^)]+)\)'
            tuples = re.findall(tuple_pattern, values_str)

            for t in tuples:
                # Split by comma, handling quoted strings
                values = self._parse_values(t)
                data.append(tuple(values))

        return data

    def _parse_values(self, values_str: str) -> List[str]:
        """Parse comma-separated values, handling quotes"""
        values = []
        current = []
        in_quote = False
        quote_char = None

        for char in values_str:
            if char in ("'", '"'):
                if not in_quote:
                    in_quote = True
                    quote_char = char
                elif char == quote_char:
                    in_quote = False
                    quote_char = None
                current.append(char)
            elif char == ',' and not in_quote:
                value = ''.join(current).strip()
                # Remove surrounding quotes
                if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
                    value = value[1:-1]
                values.append(value)
                current = []
            else:
                current.append(char)

        if current:
            value = ''.join(current).strip()
            # Remove surrounding quotes
            if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
                value = value[1:-1]
            values.append(value)

        return values


class RAGDocumentGenerator:
    """Generate RAG documents from parsed SQL data"""

    def __init__(self, tables: Dict[str, TableSchema]):
        self.tables = tables

    def generate_documents(self) -> List[Dict[str, Any]]:
        """Generate documents suitable for RAG"""
        documents = []

        # Generate overview document
        documents.append(self._generate_overview())

        # Build lookup tables for cross-table relationships
        device_map = {}  # id -> device dict
        firmware_map = {}  # id -> firmware dict
        device_firmware_map = {}  # device_id -> [firmware_id, ...]
        device_firmware_detail_map = {}  # device_id -> [{firmware_dict, relation_dict}, ...]

        # Parse devices
        if 'devices' in self.tables:
            dev_cols = [c['name'] for c in self.tables['devices'].columns]
            for row in self.tables['devices'].data:
                d = dict(zip(dev_cols, row))
                device_map[d['id']] = d

        # Parse firmwares
        if 'firmwares' in self.tables:
            fw_cols = [c['name'] for c in self.tables['firmwares'].columns]
            for row in self.tables['firmwares'].data:
                f = dict(zip(fw_cols, row))
                firmware_map[f['id']] = f

        # Parse device_firmware relationships
        if 'device_firmware' in self.tables:
            df_cols = [c['name'] for c in self.tables['device_firmware'].columns]
            for row in self.tables['device_firmware'].data:
                df = dict(zip(df_cols, row))
                dev_id = df.get('device_id')
                fw_id = df.get('firmware_id')
                if dev_id not in device_firmware_map:
                    device_firmware_map[dev_id] = []
                    device_firmware_detail_map[dev_id] = []
                device_firmware_map[dev_id].append(fw_id)
                fw_info = firmware_map.get(fw_id, {})
                device_firmware_detail_map[dev_id].append({
                    'firmware': fw_info,
                    'is_compatible': df.get('is_compatible'),
                    'is_downgradable': df.get('is_downgradable'),
                    'notes': df.get('notes'),
                })

        # Generate documents for each table
        for table_name, table_schema in self.tables.items():
            if table_name in ('device_firmware',):
                # Skip raw relationship table, we generate enriched docs below
                continue
            if table_name == 'devices':
                # Generate enriched device docs with firmware info
                docs = self._generate_enriched_device_documents(
                    table_schema.data,
                    [c['name'] for c in table_schema.columns],
                    device_firmware_detail_map,
                    firmware_map
                )
                # Also add schema doc
                schema_doc = self._generate_schema_document(table_name, table_schema)
                documents.append(schema_doc)
                documents.extend(docs)
            elif table_name == 'firmwares':
                # Generate enriched firmware docs with device info
                docs = self._generate_enriched_firmware_documents(
                    table_schema.data,
                    [c['name'] for c in table_schema.columns],
                    device_map,
                    device_firmware_map
                )
                schema_doc = self._generate_schema_document(table_name, table_schema)
                documents.append(schema_doc)
                documents.extend(docs)
            else:
                docs = self._generate_table_documents(table_name, table_schema)
                documents.extend(docs)

        # Generate device-firmware summary documents
        documents.extend(self._generate_device_firmware_summary_documents(
            device_map, firmware_map, device_firmware_detail_map
        ))

        return documents

    def _generate_overview(self) -> Dict[str, Any]:
        """Generate overview document"""
        table_summaries = []
        for name, schema in self.tables.items():
            table_summaries.append(f"- {name}: {schema.comment} ({len(schema.columns)} columns, {len(schema.data) if schema.data else 0} rows)")

        content = f"""# iOS AI Agent 数据库概览

这是一个iOS工具和越狱相关的知识库数据库。

## 数据库表结构

{chr(10).join(table_summaries)}

## 主要功能分类

1. **越狱工具** - 需要越狱才能使用的工具，包括各种越狱方式和越狱后工具
2. **免越狱工具** - 不需要越狱也能使用的工具和应用商店
3. **美化工具** - 主题、图标、字体、壁纸等设备美化工具
4. **描述文件** - 企业证书、TV证书、配置描述文件等
5. **新玩法** - 苹果隐藏功能、快捷指令、新玩法技巧

## 支持设备

- iPhone各型号
- iPad各型号
- 不同iOS版本支持

## 数据来源

数据来自iosnai数据库，包含工具、设备、固件、越狱工具等完整信息。
"""

        return {
            'id': 'overview',
            'content': content,
            'metadata': {
                'type': 'overview',
                'source': 'database_schema'
            }
        }

    def _generate_table_documents(self, table_name: str, table_schema: TableSchema) -> List[Dict[str, Any]]:
        """Generate documents for a table"""
        documents = []

        # Schema document
        schema_doc = self._generate_schema_document(table_name, table_schema)
        documents.append(schema_doc)

        # Data documents (if data exists)
        if table_schema.data:
            data_docs = self._generate_data_documents(table_name, table_schema)
            documents.extend(data_docs)

        return documents

    def _generate_schema_document(self, table_name: str, table_schema: TableSchema) -> Dict[str, Any]:
        """Generate schema document for a table"""
        columns_info = []
        for col in table_schema.columns:
            col_desc = f"- {col['name']} ({col['type']})"
            if col.get('size'):
                col_desc += f"[{col['size']}]"
            if col.get('comment'):
                col_desc += f": {col['comment']}"
            columns_info.append(col_desc)

        content = f"""# 表结构: {table_name}

## 描述
{table_schema.comment or '无描述'}

## 字段定义
{chr(10).join(columns_info)}

## 数据统计
- 总行数: {len(table_schema.data) if table_schema.data else 0}
- 总列数: {len(table_schema.columns)}
"""

        return {
            'id': f'schema_{table_name}',
            'content': content,
            'metadata': {
                'type': 'schema',
                'table': table_name,
                'row_count': len(table_schema.data) if table_schema.data else 0
            }
        }

    def _generate_data_documents(self, table_name: str, table_schema: TableSchema) -> List[Dict[str, Any]]:
        """Generate data documents for a table"""
        documents = []

        if not table_schema.data:
            return documents

        # Get column names
        column_names = [col['name'] for col in table_schema.columns]

        # Generate documents based on table type
        if table_name == 'categories':
            documents.extend(self._generate_category_documents(table_schema.data, column_names))
        elif table_name == 'subcategories':
            documents.extend(self._generate_subcategory_documents(table_schema.data, column_names))
        elif table_name == 'tools':
            documents.extend(self._generate_tool_documents(table_schema.data, column_names))
        elif table_name == 'devices':
            documents.extend(self._generate_device_documents(table_schema.data, column_names))
        elif table_name == 'firmwares':
            documents.extend(self._generate_firmware_documents(table_schema.data, column_names))
        elif table_name == 'jailbreak_tools':
            documents.extend(self._generate_jailbreak_documents(table_schema.data, column_names))
        else:
            # Generic document generation
            documents.extend(self._generate_generic_documents(table_name, table_schema.data, column_names))

        return documents

    def _generate_category_documents(self, data: List[tuple], columns: List[str]) -> List[Dict[str, Any]]:
        """Generate category documents"""
        documents = []

        for row in data:
            row_dict = dict(zip(columns, row))
            content = f"""# 工具分类: {row_dict.get('name', '')}

## 基本信息
- 分类编码: {row_dict.get('code', '')}
- 图标: {row_dict.get('icon', '')}
- 排序权重: {row_dict.get('sort_order', 0)}
- 状态: {'启用' if row_dict.get('is_active') else '禁用'}

## 描述
{row_dict.get('description', '无描述')}

## 使用场景
这是iOS工具的一级分类，包含相关的子分类和具体工具。
"""

            documents.append({
                'id': f"category_{row_dict.get('id')}",
                'content': content,
                'metadata': {
                    'type': 'category',
                    'category_id': row_dict.get('id'),
                    'category_code': row_dict.get('code'),
                    'category_name': row_dict.get('name')
                }
            })

        return documents

    def _generate_subcategory_documents(self, data: List[tuple], columns: List[str]) -> List[Dict[str, Any]]:
        """Generate subcategory documents"""
        documents = []

        for row in data:
            row_dict = dict(zip(columns, row))
            content = f"""# 子分类: {row_dict.get('name', '')}

## 基本信息
- 分类ID: {row_dict.get('category_id', '')}
- 子分类编码: {row_dict.get('code', '')}
- 排序权重: {row_dict.get('sort_order', 0)}
- 状态: {'启用' if row_dict.get('is_active') else '禁用'}

## 描述
{row_dict.get('description', '无描述')}

## 关联信息
这是工具的二级分类，属于某个一级分类下的细分类型。
"""

            documents.append({
                'id': f"subcategory_{row_dict.get('id')}",
                'content': content,
                'metadata': {
                    'type': 'subcategory',
                    'subcategory_id': row_dict.get('id'),
                    'category_id': row_dict.get('category_id'),
                    'subcategory_code': row_dict.get('code')
                }
            })

        return documents

    def _generate_tool_documents(self, data: List[tuple], columns: List[str]) -> List[Dict[str, Any]]:
        """Generate tool documents"""
        documents = []

        for row in data:
            row_dict = dict(zip(columns, row))
            content = f"""# 工具: {row_dict.get('name', '')}

## 基本信息
- 工具ID: {row_dict.get('id', '')}
- 分类ID: {row_dict.get('category_id', '')}
- 子分类ID: {row_dict.get('subcategory_id', '')}
- 版本: {row_dict.get('version', '')}
- 开发者: {row_dict.get('developer', '')}
- 官网: {row_dict.get('official_url', '')}
- 状态: {'可用' if row_dict.get('is_active') else '不可用'}

## 描述
{row_dict.get('description', '无描述')}

## 使用说明
{row_dict.get('guide_url', '无使用说明')}

## 兼容性
- 支持iOS最低版本: {row_dict.get('supported_ios_min', '未知')}
- 支持iOS最高版本: {row_dict.get('supported_ios_max', '未知')}
- 支持芯片: {row_dict.get('supported_chips', '未知')}

## 风险等级
{row_dict.get('risk_level', '未知')}

## 下载信息
- 下载链接: {row_dict.get('download_url', '无')}
- 更新日期: {row_dict.get('updated_at', '未知')}
"""

            documents.append({
                'id': f"tool_{row_dict.get('id')}",
                'content': content,
                'metadata': {
                    'type': 'tool',
                    'tool_id': row_dict.get('id'),
                    'category_id': row_dict.get('category_id'),
                    'subcategory_id': row_dict.get('subcategory_id'),
                    'tool_name': row_dict.get('name'),
                    'risk_level': row_dict.get('risk_level')
                }
            })

        return documents

    def _generate_device_documents(self, data: List[tuple], columns: List[str]) -> List[Dict[str, Any]]:
        """Generate device documents"""
        documents = []

        for row in data:
            row_dict = dict(zip(columns, row))
            content = f"""# 设备: {row_dict.get('name', '')}

## 基本信息
- 设备ID: {row_dict.get('id', '')}
- 设备标识符: {row_dict.get('identifier', '')}
- 设备类型: {row_dict.get('type', '')}
- 芯片: {row_dict.get('chip', '')}
- 发布年份: {row_dict.get('release_year', '')}

## 支持信息
- 最低支持iOS版本: {row_dict.get('min_ios_version', '')}
- 最高支持iOS版本: {row_dict.get('max_ios_version', '')}
- 固件数量: {row_dict.get('firmware_count', '')}
- 可降级固件数量: {row_dict.get('downgradable_count', '')}

## 状态
- 是否启用: {'是' if row_dict.get('is_active') else '否'}
"""

            documents.append({
                'id': f"device_{row_dict.get('id')}",
                'content': content,
                'metadata': {
                    'type': 'device',
                    'device_id': row_dict.get('id'),
                    'device_identifier': row_dict.get('identifier'),
                    'device_name': row_dict.get('name')
                }
            })

        return documents

    def _generate_firmware_documents(self, data: List[tuple], columns: List[str]) -> List[Dict[str, Any]]:
        """Generate firmware documents"""
        documents = []

        for row in data:
            row_dict = dict(zip(columns, row))
            content = f"""# 固件版本: {row_dict.get('version', '')}

## 基本信息
- 固件ID: {row_dict.get('id', '')}
- 版本号: {row_dict.get('version', '')}
- 构建号: {row_dict.get('build_number', '')}
- 类型: {row_dict.get('type', '')}
- 发布日期: {row_dict.get('release_date', '')}
- 文件大小: {row_dict.get('file_size', '')}

## 下载信息
- OTA URL: {row_dict.get('ota_url', '无')}
- IPSW URL: {row_dict.get('ipsw_url', '无')}

## 签名状态
- 是否签名: {'是' if row_dict.get('is_signed') else '否'}

## 更新日志
{row_dict.get('changelog', '无更新日志')}

## 安全内容
{row_dict.get('security_content', '无安全内容')}
"""

            documents.append({
                'id': f"firmware_{row_dict.get('id')}",
                'content': content,
                'metadata': {
                    'type': 'firmware',
                    'firmware_id': row_dict.get('id'),
                    'firmware_version': row_dict.get('version'),
                    'build_number': row_dict.get('build_number')
                }
            })

        return documents

    def _generate_enriched_device_documents(
        self,
        data: List[tuple],
        columns: List[str],
        device_firmware_detail_map: dict,
        firmware_map: dict
    ) -> List[Dict[str, Any]]:
        """Generate enriched device documents with firmware info"""
        documents = []

        for row in data:
            row_dict = dict(zip(columns, row))
            dev_id = row_dict.get('id')
            fw_details = device_firmware_detail_map.get(dev_id, [])

            # Separate signed and unsigned firmware
            signed_versions = []
            all_versions = []
            downgradable_count = 0

            for detail in fw_details:
                fw = detail.get('firmware', {})
                ver = fw.get('version', '')
                if not ver:
                    continue
                is_signed = fw.get('is_signed') == '1'
                is_downgradable = detail.get('is_downgradable') == '1'

                if is_downgradable:
                    downgradable_count += 1

                # Clean version name (remove "iOS " prefix if present)
                ver_clean = ver.replace('iOS ', '').replace('iOS iOS ', '').strip()
                # Remove "macOS" entries
                if 'macOS' in ver_clean:
                    continue

                all_versions.append(ver_clean)
                if is_signed:
                    signed_versions.append(ver_clean)

            # Format signed versions (what users can actually install)
            if signed_versions:
                # Group by major version for readability
                fw_text = '\n'.join([f"- iOS {v}" for v in signed_versions[:25]])
                if len(signed_versions) > 25:
                    fw_text += f"\n- ...共 {len(signed_versions)} 个可刷版本"
            else:
                fw_text = '- 暂无可签名固件'

            content = f"""# 设备: {row_dict.get('name', '')}

## 基本信息
- 设备ID: {dev_id}
- 设备标识符: {row_dict.get('identifier', '')}
- 设备类型: {row_dict.get('type', '')}
- 芯片: {row_dict.get('chip', '')}
- 发布年份: {row_dict.get('release_year', '')}

## 当前可刷固件（已签名）
{fw_text}

## 统计
- 可刷固件数: {len(signed_versions)}
- 可降级固件数: {downgradable_count}
- 历史固件总数: {len(all_versions)}
"""

            documents.append({
                'id': f"device_{dev_id}",
                'content': content,
                'metadata': {
                    'type': 'device',
                    'device_id': dev_id,
                    'device_identifier': row_dict.get('identifier'),
                    'device_name': row_dict.get('name'),
                    'signed_count': len(signed_versions)
                }
            })

        return documents

    def _generate_enriched_firmware_documents(
        self,
        data: List[tuple],
        columns: List[str],
        device_map: dict,
        device_firmware_map: dict
    ) -> List[Dict[str, Any]]:
        """Generate enriched firmware documents with device info"""
        # Build reverse map: firmware_id -> [device_name, ...]
        fw_device_map = {}
        for dev_id, fw_ids in device_firmware_map.items():
            dev = device_map.get(dev_id, {})
            dev_name = dev.get('name', '')
            for fw_id in fw_ids:
                if fw_id not in fw_device_map:
                    fw_device_map[fw_id] = []
                if dev_name:
                    fw_device_map[fw_id].append(dev_name)

        documents = []
        for row in data:
            row_dict = dict(zip(columns, row))
            fw_id = row_dict.get('id')
            device_names = fw_device_map.get(fw_id, [])
            # Deduplicate and limit
            unique_devices = list(dict.fromkeys(device_names))[:30]
            device_text = '\n'.join([f"- {name}" for name in unique_devices]) if unique_devices else '- 未知'

            content = f"""# 固件版本: iOS {row_dict.get('version', '')}

## 基本信息
- 固件ID: {fw_id}
- 版本号: iOS {row_dict.get('version', '')}
- 构建号: {row_dict.get('build_number', '')}
- 发布日期: {row_dict.get('release_date', '')}
- 文件大小: {row_dict.get('file_size', '')}

## 签名状态
- 是否签名: {'是' if row_dict.get('is_signed') == '1' else '否'}

## 支持设备
{device_text}

## 下载信息
- IPSW URL: {row_dict.get('ipsw_url', '无')}

## 更新日志
{row_dict.get('changelog', '无更新日志')}

## 安全内容
{row_dict.get('security_content', '无安全内容')}
"""

            documents.append({
                'id': f"firmware_{fw_id}",
                'content': content,
                'metadata': {
                    'type': 'firmware',
                    'firmware_id': fw_id,
                    'firmware_version': row_dict.get('version'),
                    'build_number': row_dict.get('build_number'),
                    'device_count': len(unique_devices)
                }
            })

        return documents

    def _generate_device_firmware_summary_documents(
        self,
        device_map: dict,
        firmware_map: dict,
        device_firmware_detail_map: dict
    ) -> List[Dict[str, Any]]:
        """Generate per-device firmware summary documents for key devices"""
        documents = []

        # Generate summary for each device with firmware info
        for dev in list(device_map.values()):
            dev_id = dev.get('id')
            dev_name = dev.get('name', '')
            fw_details = device_firmware_detail_map.get(dev_id, [])
            if not fw_details:
                continue

            # Get signed firmware versions only (what users can install)
            signed_versions = []
            downgradable_count = 0
            for detail in fw_details:
                fw = detail.get('firmware', {})
                ver = fw.get('version', '')
                if not ver:
                    continue
                if fw.get('is_signed') == '1':
                    # Clean version name
                    ver_clean = ver.replace('iOS ', '').replace('iOS iOS ', '').strip()
                    if 'macOS' in ver_clean:
                        continue
                    signed_versions.append(ver_clean)
                if detail.get('is_downgradable') == '1':
                    downgradable_count += 1

            if not signed_versions:
                continue

            content = f"""# {dev_name} 固件信息

## 设备信息
- 设备名称: {dev_name}
- 设备标识符: {dev.get('identifier', '')}
- 设备类型: {dev.get('type', '')}
- 芯片: {dev.get('chip', '')}
- 发布年份: {dev.get('release_year', '')}

## 当前可刷固件
{chr(10).join(['- iOS ' + v for v in signed_versions[:20]])}
{('- ...共 ' + str(len(signed_versions)) + ' 个可刷版本') if len(signed_versions) > 20 else ''}

## 统计
- 可刷固件数: {len(signed_versions)}
- 可降级固件数: {downgradable_count}
"""

            documents.append({
                'id': f"device_fw_summary_{dev_id}",
                'content': content,
                'metadata': {
                    'type': 'device_firmware_summary',
                    'device_id': dev_id,
                    'device_name': dev_name,
                    'signed_count': len(signed_versions)
                }
            })

        return documents

    def _generate_jailbreak_documents(self, data: List[tuple], columns: List[str]) -> List[Dict[str, Any]]:
        """Generate jailbreak tool documents"""
        documents = []

        for row in data:
            row_dict = dict(zip(columns, row))
            content = f"""# 越狱工具: {row_dict.get('name', '')}

## 基本信息
- 工具ID: {row_dict.get('id', '')}
- 版本: {row_dict.get('version', '')}
- 开发者: {row_dict.get('developer', '')}
- 官网: {row_dict.get('official_url', '')}
- 越狱类型: {row_dict.get('type', '')}

## 描述
{row_dict.get('description', '无描述')}

## 支持信息
- 支持iOS最低版本: {row_dict.get('supported_ios_min', '未知')}
- 支持iOS最高版本: {row_dict.get('supported_ios_max', '未知')}
- 支持芯片: {row_dict.get('supported_chips', '未知')}

## 使用说明
{row_dict.get('guide_url', '无使用说明')}

## 风险等级
{row_dict.get('risk_level', '未知')}

## 下载信息
- 下载链接: {row_dict.get('download_url', '无')}
- 更新日期: {row_dict.get('updated_at', '未知')}
"""

            documents.append({
                'id': f"jailbreak_{row_dict.get('id')}",
                'content': content,
                'metadata': {
                    'type': 'jailbreak_tool',
                    'tool_id': row_dict.get('id'),
                    'tool_name': row_dict.get('name'),
                    'jailbreak_type': row_dict.get('type')
                }
            })

        return documents

    def _generate_generic_documents(self, table_name: str, data: List[tuple], columns: List[str]) -> List[Dict[str, Any]]:
        """Generate generic documents for other tables"""
        documents = []

        for i, row in enumerate(data[:100]):  # Limit to first 100 rows
            row_dict = dict(zip(columns, row))

            # Create content from all fields
            fields = []
            for col, val in row_dict.items():
                if val and str(val).strip():
                    fields.append(f"- {col}: {val}")

            content = f"""# {table_name} 记录 #{i+1}

## 数据字段
{chr(10).join(fields)}

## 来源
来自数据库表 {table_name}
"""

            documents.append({
                'id': f"{table_name}_{i}",
                'content': content,
                'metadata': {
                    'type': 'data',
                    'table': table_name,
                    'record_index': i
                }
            })

        return documents


def convert_sql_to_rag(sql_file_path: str, output_dir: str):
    """Main function to convert SQL file to RAG documents"""
    print(f"Parsing SQL file: {sql_file_path}")

    # Parse SQL file
    parser = SQLParser(sql_file_path)
    tables = parser.parse()

    print(f"Found {len(tables)} tables")

    # Generate documents
    generator = RAGDocumentGenerator(tables)
    documents = generator.generate_documents()

    print(f"Generated {len(documents)} documents")

    # Save documents
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save as JSON
    output_file = output_path / 'rag_documents.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)

    print(f"Documents saved to: {output_file}")

    # Save individual documents
    docs_dir = output_path / 'documents'
    docs_dir.mkdir(exist_ok=True)

    for doc in documents:
        doc_file = docs_dir / f"{doc['id']}.md"
        with open(doc_file, 'w', encoding='utf-8') as f:
            f.write(doc['content'])

    print(f"Individual documents saved to: {docs_dir}")

    return documents


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 3:
        print("Usage: python sql_to_rag.py <sql_file> <output_dir>")
        sys.exit(1)

    sql_file = sys.argv[1]
    output_dir = sys.argv[2]

    convert_sql_to_rag(sql_file, output_dir)
