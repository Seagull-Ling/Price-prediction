# -*- coding: utf-8 -*-
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CODE_PATH = os.path.join(BASE_DIR, '01.中间数据', '任务2-1 data_code.csv')
DATA_GP_PATH = os.path.join(BASE_DIR, '01.中间数据', '任务2-2 data_gp.csv')
FARMING2_PATH = os.path.join(BASE_DIR, '数据', 'farming2.csv')
PRODUCT_MARKET_PATH = os.path.join(BASE_DIR, '数据', 'product_market.csv')

print("=" * 60)
print("检查数据文件")
print("=" * 60)

print("\n1. 检查 任务2-1 data_code.csv 列名:")
try:
    df_code = pd.read_csv(DATA_CODE_PATH, encoding='gbk')
    print(f"   GBK 编码读取成功")
    print(f"   列名: {df_code.columns.tolist()}")
    print(f"   前3行:\n{df_code.head(3)}")
except Exception as e:
    print(f"   GBK 读取失败: {e}")
    try:
        df_code = pd.read_csv(DATA_CODE_PATH, encoding='utf-8')
        print(f"   UTF-8 编码读取成功")
        print(f"   列名: {df_code.columns.tolist()}")
    except Exception as e2:
        print(f"   UTF-8 读取也失败: {e2}")

print("\n2. 检查 farming2.csv 列名:")
try:
    df_farming = pd.read_csv(FARMING2_PATH, encoding='gbk')
    print(f"   列名: {df_farming.columns.tolist()}")
    print(f"   前3行:\n{df_farming.head(3)}")
except Exception as e:
    print(f"   读取失败: {e}")

print("\n3. 检查 product_market.csv 列名:")
try:
    df_product = pd.read_csv(PRODUCT_MARKET_PATH)
    print(f"   列名: {df_product.columns.tolist()}")
    print(f"   前3行:\n{df_product.head(3)}")
except Exception as e:
    print(f"   读取失败: {e}")

print("\n4. 检查 任务2-2 data_gp.csv 列名:")
try:
    df_gp = pd.read_csv(DATA_GP_PATH)
    print(f"   列名: {df_gp.columns.tolist()}")
    print(f"   前3行:\n{df_gp.head(3)}")
except Exception as e:
    print(f"   读取失败: {e}")

print("\n" + "=" * 60)
print("检查映射关系")
print("=" * 60)

product_mapping = {}
market_mapping = {}

print("\n从 farming2.csv 建立映射:")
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

print("\n5. 检查 data_code 中的哈希值是否存在于映射中:")
sample_hashes = [
    'B6AB74C037191093D90AE2B7174A17E2',
    '46C2FCE254C74B03296E8899B265154F',
    'EF5995668E550FD40C0A6DBF34DFEB6E'
]

for h in sample_hashes:
    if h in product_mapping:
        print(f"   产品 {h[:12]}... -> {product_mapping[h]['display_name']}")
    else:
        print(f"   产品 {h[:12]}... -> 未找到映射")

print("\n6. 检查 data_gp 中的哈希值:")
gp_product_hashes = df_gp['农产品名称映射值'].unique()[:5]
gp_market_hashes = df_gp['市场名称映射值'].unique()[:5]

print(f"   前5个产品哈希: {[str(h) for h in gp_product_hashes]}")
print(f"   前5个市场哈希: {[str(h) for h in gp_market_hashes]}")

for h in gp_product_hashes:
    h_str = str(h)
    if h_str in product_mapping:
        print(f"   产品 {h_str[:12]}... -> {product_mapping[h_str]['display_name']}")
    else:
        print(f"   产品 {h_str[:12]}... -> 未找到映射")

print("\n" + "=" * 60)
print("检查完成")
print("=" * 60)
