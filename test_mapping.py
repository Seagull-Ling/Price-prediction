# -*- coding: utf-8 -*-
import os
import sys
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

print("=" * 60)
print("测试数据加载和映射关系")
print("=" * 60)

DATA_CODE_PATH = os.path.join(BASE_DIR, '01.中间数据', '任务2-1 data_code.csv')
DATA_GP_PATH = os.path.join(BASE_DIR, '01.中间数据', '任务2-2 data_gp.csv')
FARMING2_PATH = os.path.join(BASE_DIR, '数据', 'farming2.csv')
PRODUCT_MARKET_PATH = os.path.join(BASE_DIR, '数据', 'product_market.csv')

product_mapping = {}
market_mapping = {}

print("\n1. 加载 farming2.csv (UTF-8):")
df_farming = pd.read_csv(FARMING2_PATH, encoding='utf-8')
print(f"   共 {len(df_farming)} 行")
print(f"   列名: {df_farming.columns.tolist()}")

print("\n2. 建立映射关系:")
for idx, row in df_farming.iterrows():
    product_hash = str(row['农产品名称映射值'])
    market_hash = str(row['市场名称映射值'])
    
    if product_hash not in product_mapping:
        category = str(row['农产品类别']) if pd.notna(row.get('农产品类别')) else '未知'
        color = str(row['颜色']) if pd.notna(row.get('颜色')) and row['颜色'] != '\\N' else ''
        display_name = category
        if color:
            display_name += f" ({color})"
        product_mapping[product_hash] = {
            'category': category,
            'display_name': display_name,
            'short_name': f"{category}_{product_hash[:6]}"
        }
    
    if market_hash not in market_mapping:
        province = str(row['农产品市场所在省份']) if pd.notna(row.get('农产品市场所在省份')) else '未知'
        market_mapping[market_hash] = {
            'province': province,
            'display_name': f"{province}市场",
            'short_name': f"{province}_{market_hash[:6]}"
        }

print(f"   产品映射: {len(product_mapping)} 个")
print(f"   市场映射: {len(market_mapping)} 个")

print("\n3. 加载 product_market.csv 并补充映射:")
df_product = pd.read_csv(PRODUCT_MARKET_PATH)
print(f"   共 {len(df_product)} 行")

for idx, row in df_product.iterrows():
    product_hash = str(row['农产品名称映射值'])
    market_hash = str(row['市场名称映射值'])
    
    if product_hash not in product_mapping:
        category = str(row['农产品类别']) if pd.notna(row.get('农产品类别')) else '未知'
        product_mapping[product_hash] = {
            'category': category,
            'display_name': category,
            'short_name': f"{category}_{product_hash[:6]}"
        }
    
    if market_hash not in market_mapping:
        province = str(row['农产品市场所在省份']) if pd.notna(row.get('农产品市场所在省份')) else '未知'
        market_mapping[market_hash] = {
            'province': province,
            'display_name': f"{province}市场",
            'short_name': f"{province}_{market_hash[:6]}"
        }

print(f"   补充后 - 产品映射: {len(product_mapping)} 个")
print(f"   补充后 - 市场映射: {len(market_mapping)} 个")

print("\n4. 检查 data_code.csv 中的哈希值:")
data_code = pd.read_csv(DATA_CODE_PATH, encoding='gbk')
print(f"   共 {len(data_code)} 行")
print(f"   列名: {data_code.columns.tolist()}")

not_found_products = []
not_found_markets = []

for idx, row in data_code.head(20).iterrows():
    product_hash = str(row['农产品名称映射值'])
    market_hash = str(row['市场名称映射值'])
    
    if product_hash not in product_mapping:
        not_found_products.append(product_hash)
    if market_hash not in market_mapping:
        not_found_markets.append(market_hash)

print(f"\n   前20个产品哈希中未找到映射的: {len(set(not_found_products))} 个")
print(f"   前20个市场哈希中未找到映射的: {len(set(not_found_markets))} 个")

if not_found_products:
    print(f"\n   未找到的产品哈希示例: {list(set(not_found_products))[:5]}")
if not_found_markets:
    print(f"   未找到的市场哈希示例: {list(set(not_found_markets))[:5]}")

print("\n5. 检查 data_gp.csv 中的哈希值:")
data_gp = pd.read_csv(DATA_GP_PATH)
print(f"   共 {len(data_gp)} 行")
print(f"   列名: {data_gp.columns.tolist()}")

gp_product_hashes = data_gp['农产品名称映射值'].unique()
gp_market_hashes = data_gp['市场名称映射值'].unique()

print(f"\n   唯一产品哈希数: {len(gp_product_hashes)}")
print(f"   唯一市场哈希数: {len(gp_market_hashes)}")

gp_not_found_products = []
for h in gp_product_hashes[:20]:
    h_str = str(h)
    if h_str not in product_mapping:
        gp_not_found_products.append(h_str)

print(f"\n   前20个 data_gp 产品哈希中未找到映射的: {len(gp_not_found_products)} 个")
if gp_not_found_products:
    print(f"   示例: {gp_not_found_products[:5]}")

print("\n" + "=" * 60)
print("测试完成")
print("=" * 60)
