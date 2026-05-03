import pandas as pd
import os

base_dir = r'd:\Price-prediction'
data_code_path = os.path.join(base_dir, '01.中间数据', '任务2-1 data_code.csv')
data_gp_path = os.path.join(base_dir, '01.中间数据', '任务2-2 data_gp.csv')

print('=== data_code.csv 列名 ===')
df1 = pd.read_csv(data_code_path, encoding='gbk')
print(df1.columns.tolist())
print(f'行数: {len(df1)}')
print()

print('=== data_gp.csv 列名 ===')
df2 = pd.read_csv(data_gp_path)
print(df2.columns.tolist())
print(f'行数: {len(df2)}')
print()

print('=== 前5行 data_code ===')
print(df1.head())
print()

print('=== 前5行 data_gp ===')
print(df2.head())
