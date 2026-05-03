# -*- coding: utf-8 -*-
import pandas as pd
import os

BASE_DIR = r'd:\Price-prediction'

farming2_path = os.path.join(BASE_DIR, '数据', 'farming2.csv')
product_market_path = os.path.join(BASE_DIR, '数据', 'product_market.csv')
data_code_path = os.path.join(BASE_DIR, '01.中间数据', '任务2-1 data_code.csv')

print("正在读取原始数据...")
df_farming = pd.read_csv(farming2_path, encoding='gbk')
print(f"farming2.csv: {len(df_farming)} 行")

df_product = pd.read_csv(product_market_path)
print(f"product_market.csv: {len(df_product)} 行")

df_code = pd.read_csv(data_code_path, encoding='gbk')
print(f"data_code.csv: {len(df_code)} 行")

print("\n正在建立映射关系...")

product_mapping = {}
for idx, row in df_farming.iterrows():
    hash_val = row['农产品名称映射值']
    if hash_val not in product_mapping:
        info = {
            'category': row['农产品类别'],
            'name': row['农产品名称映射值'],
            'display_name': f"{row['农产品类别']}"
        }
        if pd.notna(row.get('颜色')) and row['颜色'] != '\\N':
            info['display_name'] += f" ({row['颜色']})"
        product_mapping[hash_val] = info

for idx, row in df_product.iterrows():
    hash_val = row['农产品名称映射值']
    if hash_val not in product_mapping:
        info = {
            'category': row['农产品类别'],
            'name': row['农产品名称映射值'],
            'display_name': f"{row['农产品类别']}"
        }
        product_mapping[hash_val] = info

market_mapping = {}
for idx, row in df_farming.iterrows():
    hash_val = row['市场名称映射值']
    if hash_val not in market_mapping:
        province = row['农产品市场所在省份'] if pd.notna(row.get('农产品市场所在省份')) else '未知'
        market_mapping[hash_val] = {
            'province': province,
            'display_name': f"{province}市场"
        }

for idx, row in df_product.iterrows():
    hash_val = row['市场名称映射值']
    if hash_val not in market_mapping:
        province = row['农产品市场所在省份'] if pd.notna(row.get('农产品市场所在省份')) else '未知'
        market_mapping[hash_val] = {
            'province': province,
            'display_name': f"{province}市场"
        }

print(f"产品映射: {len(product_mapping)} 个")
print(f"市场映射: {len(market_mapping)} 个")

print("\n正在为data_code中的产品添加显示名称...")
products_with_names = []
seen = set()

for idx, row in df_code.iterrows():
    product_hash = row['农产品名称映射值']
    market_hash = row['市场名称映射值']
    key = (product_hash, market_hash)
    
    if key not in seen:
        seen.add(key)
        
        product_info = product_mapping.get(product_hash, {
            'category': '未知',
            'display_name': f'产品_{product_hash[:8]}'
        })
        
        market_info = market_mapping.get(market_hash, {
            'province': '未知',
            'display_name': f'市场_{market_hash[:8]}'
        })
        
        products_with_names.append({
            'product_hash': product_hash,
            'market_hash': market_hash,
            'product_category': product_info.get('category', '未知'),
            'product_display': product_info.get('display_name', product_hash[:12]),
            'market_province': market_info.get('province', '未知'),
            'market_display': market_info.get('display_name', market_hash[:12])
        })

df_products = pd.DataFrame(products_with_names)
output_path = os.path.join(BASE_DIR, '01.中间数据', '产品映射表.csv')
df_products.to_csv(output_path, index=False, encoding='utf-8-sig')
print(f"\n映射表已保存到: {output_path}")
print(f"共 {len(products_with_names)} 个产品-市场组合")

print("\n示例数据:")
print(df_products.head(10))
