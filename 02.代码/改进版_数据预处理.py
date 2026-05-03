# -*- coding: utf-8 -*-
"""
数据预处理改进版
- 使用相对路径
- 修复路径问题
"""

import pandas as pd
import numpy as np
import os
from pandas import to_datetime

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(base_dir, '数据')
output_dir = os.path.join(base_dir, '01.中间数据')

print(f"项目目录: {base_dir}")
print(f"数据目录: {data_dir}")
print(f"输出目录: {output_dir}")

farming_path = os.path.join(data_dir, 'farming2.csv')
product_path = os.path.join(data_dir, 'product_market.csv')

print(f"\n正在读取数据...")
print(f"  farming2.csv: {farming_path}")
print(f"  product_market.csv: {product_path}")

try:
    data = pd.read_csv(farming_path, encoding='gbk')
except:
    data = pd.read_csv(farming_path, encoding='utf-8')

try:
    data2 = pd.read_csv(product_path, encoding='gbk')
except:
    data2 = pd.read_csv(product_path, encoding='utf-8')

print(f"farming2.csv 原始数据量: {data.shape}")
print(f"product_market.csv 原始数据量: {data2.shape}")

data.drop_duplicates(subset=None, keep='first', inplace=True)
print(f"去重后数据量: {data.shape}")

cols_to_drop = [0, 2, 4, 5, 6, 7, 11]
data.drop(data.columns[cols_to_drop], axis=1, inplace=True)

data_code = data.drop_duplicates(subset=data.columns[[0, 1]], keep='first', inplace=False)
print(f"farming2.csv 中产品-市场组合数: {data_code.shape}")

data2_code = data2.drop_duplicates(subset=['农产品名称映射值', '市场名称映射值'], keep='first', inplace=False)
print(f"product_market.csv 中产品-市场组合数: {data2_code.shape}")

datacd_sum = pd.concat([data_code, data2_code])
datacd_same = datacd_sum.drop_duplicates(
    subset=['农产品名称映射值', '市场名称映射值'], keep='first', inplace=False
)
datacd_norepeat = datacd_sum.drop_duplicates(
    subset=['农产品名称映射值', '市场名称映射值'], keep=False, inplace=False
)
datacd_sum2 = pd.concat([datacd_same, datacd_norepeat])
data_cd = datacd_sum2.drop_duplicates(
    subset=['农产品名称映射值', '市场名称映射值'], keep=False, inplace=False
)

data_code_output = os.path.join(output_dir, '任务2-1 data_code.csv')
data_cd.to_csv(data_code_output, index=False, encoding='utf-8-sig')
print(f"已保存: {data_code_output}")

data_copy = data
data_group = data_copy.groupby(
    ['市场名称映射值', '农产品名称映射值', '数据发布时间']
)[['平均交易价格', '最高交易价格', '最低交易价格']].mean()
data_group = data_group.reset_index()

data.drop_duplicates(
    subset=['市场名称映射值', '数据发布时间', '农产品名称映射值'],
    keep='first', inplace=True
)

data_pj = data_group.loc[
    (data_group['平均交易价格'] == 0) & 
    (data_group['最高交易价格'] != 0) & 
    (data_group['最低交易价格'] != 0)
]
if len(data_pj) > 0:
    data_pj['平均交易价格'] = (data_pj['最高交易价格'] + data_pj['最低交易价格']) / 2
    data_gpsum = pd.concat([data_pj, data_group])
    data_gp = data_gpsum.drop_duplicates(
        subset=['市场名称映射值', '数据发布时间', '农产品名称映射值'],
        keep='first'
    )
else:
    data_gp = data_group

data_gp_output = os.path.join(output_dir, '任务2-2 data_gp.csv')
data_gp.to_csv(data_gp_output, index=False, encoding='utf-8-sig')
print(f"已保存: {data_gp_output}")

print(f"\n数据预处理完成!")
print(f"  产品-市场组合数: {len(data_cd)}")
print(f"  价格记录数: {len(data_gp)}")
