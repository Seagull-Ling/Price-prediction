# -*- coding: utf-8 -*-
import os
import chardet

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FARMING2_PATH = os.path.join(BASE_DIR, '数据', 'farming2.csv')

print("检测 farming2.csv 编码...")

with open(FARMING2_PATH, 'rb') as f:
    raw_data = f.read(100000)
    result = chardet.detect(raw_data)
    print(f"检测结果: {result}")

print("\n尝试用不同编码读取:")
encodings = ['utf-8', 'gbk', 'gb2312', 'gb18030', 'utf-8-sig', 'latin1', 'cp1252', 'iso-8859-1']

import pandas as pd

for encoding in encodings:
    try:
        df = pd.read_csv(FARMING2_PATH, encoding=encoding, nrows=5)
        print(f"  {encoding}: 成功! 列名: {df.columns.tolist()}")
        print(f"     第一行: {df.iloc[0].tolist()[:3]}")
    except Exception as e:
        print(f"  {encoding}: 失败 - {type(e).__name__}: {str(e)[:80]}")
