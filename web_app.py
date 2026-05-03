# -*- coding: utf-8 -*-
import os
import io
import sys
import json
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from datetime import datetime
import threading

app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CODE_PATH = os.path.join(BASE_DIR, '01.中间数据', '任务2-1 data_code.csv')
DATA_GP_PATH = os.path.join(BASE_DIR, '01.中间数据', '任务2-2 data_gp.csv')
FARMING2_PATH = os.path.join(BASE_DIR, '数据', 'farming2.csv')
PRODUCT_MARKET_PATH = os.path.join(BASE_DIR, '数据', 'product_market.csv')

data_code = None
data_gp = None
products_list = None
product_mapping = {}
market_mapping = {}

def read_csv_with_encoding(filepath, default_encoding='utf-8'):
    encodings = [default_encoding, 'gbk', 'gb2312', 'gb18030', 'utf-8-sig', 'latin1']
    last_error = None
    
    for encoding in encodings:
        try:
            df = pd.read_csv(filepath, encoding=encoding)
            print(f"      成功使用 {encoding} 编码读取")
            return df
        except (UnicodeDecodeError, UnicodeError) as e:
            last_error = e
            continue
        except Exception:
            continue
    
    raise last_error if last_error else Exception(f"无法读取文件 {filepath}")

def build_mapping_from_df(df):
    mapping = {}
    market_mapping = {}
    
    unique_products = df.drop_duplicates(subset=['农产品名称映射值'])
    unique_markets = df.drop_duplicates(subset=['市场名称映射值'])
    
    for idx, row in unique_products.iterrows():
        product_hash = str(row['农产品名称映射值'])
        if product_hash not in mapping:
            category = str(row['农产品类别']) if pd.notna(row.get('农产品类别')) else '未知'
            color = str(row['颜色']) if pd.notna(row.get('颜色')) and str(row['颜色']) not in ['\\N', 'nan', 'None'] else ''
            display_name = category
            if color:
                display_name += f" ({color})"
            mapping[product_hash] = {
                'category': category,
                'display_name': display_name,
                'short_name': f"{category}_{product_hash[:6]}"
            }
    
    for idx, row in unique_markets.iterrows():
        market_hash = str(row['市场名称映射值'])
        if market_hash not in market_mapping:
            province = str(row['农产品市场所在省份']) if pd.notna(row.get('农产品市场所在省份')) else '未知'
            market_mapping[market_hash] = {
                'province': province,
                'display_name': f"{province}市场",
                'short_name': f"{province}_{market_hash[:6]}"
            }
    
    return mapping, market_mapping

def load_data():
    global data_code, data_gp, products_list, product_mapping, market_mapping
    
    print("=" * 60)
    print("正在加载数据...")
    print("=" * 60)
    
    print(f"1. 加载 data_code.csv...")
    data_code = read_csv_with_encoding(DATA_CODE_PATH, 'gbk')
    print(f"   共 {len(data_code)} 行")
    print(f"   列名: {data_code.columns.tolist()}")
    
    print(f"2. 加载 data_gp.csv...")
    data_gp = pd.read_csv(DATA_GP_PATH)
    data_gp['数据发布时间'] = pd.to_datetime(data_gp['数据发布时间'])
    print(f"   共 {len(data_gp)} 行")
    print(f"   列名: {data_gp.columns.tolist()}")
    
    print(f"3. 建立名称映射关系...")
    print(f"   从 farming2.csv 加载 (UTF-8)...")
    df_farming = pd.read_csv(FARMING2_PATH, encoding='utf-8', low_memory=False)
    print(f"   共 {len(df_farming)} 行")
    
    print(f"   提取唯一产品和市场映射...")
    product_mapping, market_mapping = build_mapping_from_df(df_farming)
    print(f"   产品映射: {len(product_mapping)} 个")
    print(f"   市场映射: {len(market_mapping)} 个")
    
    print(f"   从 product_market.csv 补充映射...")
    df_product = pd.read_csv(PRODUCT_MARKET_PATH)
    print(f"   共 {len(df_product)} 行")
    
    add_product_mapping, add_market_mapping = build_mapping_from_df(df_product)
    
    for h, info in add_product_mapping.items():
        if h not in product_mapping:
            product_mapping[h] = info
    
    for h, info in add_market_mapping.items():
        if h not in market_mapping:
            market_mapping[h] = info
    
    print(f"   补充后 - 产品映射: {len(product_mapping)} 个")
    print(f"   补充后 - 市场映射: {len(market_mapping)} 个")
    
    print(f"4. 构建产品列表...")
    products_list = []
    seen = set()
    
    for idx, row in data_code.iterrows():
        product_hash = str(row['农产品名称映射值'])
        market_hash = str(row['市场名称映射值'])
        key = (product_hash, market_hash)
        
        if key not in seen:
            seen.add(key)
            
            p_info = product_mapping.get(product_hash, {
                'category': '未知',
                'display_name': f'产品_{product_hash[:8]}',
                'short_name': f'产品_{product_hash[:6]}'
            })
            
            m_info = market_mapping.get(market_hash, {
                'province': '未知',
                'display_name': f'市场_{market_hash[:8]}',
                'short_name': f'市场_{market_hash[:6]}'
            })
            
            products_list.append({
                'id': len(products_list),
                'product_hash': product_hash,
                'market_hash': market_hash,
                'product_category': p_info.get('category', '未知'),
                'product_display': p_info.get('display_name', product_hash[:12]),
                'product_short': p_info.get('short_name', product_hash[:8]),
                'market_province': m_info.get('province', '未知'),
                'market_display': m_info.get('display_name', market_hash[:12]),
                'market_short': m_info.get('short_name', market_hash[:8])
            })
    
    print(f"   共 {len(products_list)} 个产品-市场组合")
    print("=" * 60)
    
    if products_list:
        print("\n示例产品:")
        for p in products_list[:5]:
            print(f"  - {p['product_display']} @ {p['market_display']}")

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def train_and_predict(product_hash, market_hash):
    product_data = data_gp[
        (data_gp['农产品名称映射值'].astype(str) == product_hash) & 
        (data_gp['市场名称映射值'].astype(str) == market_hash)
    ].copy()
    
    if product_data.empty:
        return None
    
    product_data = product_data.drop_duplicates(subset='数据发布时间', keep='last')
    product_data = product_data.sort_values(by='数据发布时间', ascending=True)
    
    x = product_data['数据发布时间'].dt.day
    y = product_data['平均交易价格']
    
    def is_constant(series):
        if len(series) <= 1:
            return True
        first_val = series.iloc[0]
        return (series == first_val).all()
    
    p_info = product_mapping.get(product_hash, {'display_name': product_hash[:12]})
    m_info = market_mapping.get(market_hash, {'display_name': market_hash[:12]})
    
    result = {
        'product_hash': product_hash,
        'market_hash': market_hash,
        'product_display': p_info.get('display_name', product_hash[:12]),
        'market_display': m_info.get('display_name', market_hash[:12]),
        'history_dates': product_data['数据发布时间'].dt.strftime('%Y-%m-%d').tolist(),
        'history_prices': [float(v) for v in y.tolist()],
        'all_prices_constant': False,
        'constant_price': None,
        'test_error': None,
        'train_errors': [],
        'predictions': [],
        'prediction_days': [],
        'y_test_actual': [],
        'y_test_pred': [],
        'data_count': len(product_data)
    }
    
    if is_constant(y):
        result['all_prices_constant'] = True
        result['constant_price'] = float(y.iloc[0]) if len(y) > 0 else 0
        result['predictions'] = [result['constant_price']] * 31
        result['prediction_days'] = list(range(1, 32))
        return result
    
    x = x.astype(float)
    y = y.astype(float)
    
    x1 = preprocessing.minmax_scale(x)
    y1 = preprocessing.minmax_scale(y)
    
    x1 = np.array(x1)
    y1 = np.array(y1)
    
    x_train, x_test, y_train, y_test = train_test_split(x1, y1, test_size=0.2, random_state=42)
    
    yita = 0.15
    out_in = np.array([0.0, 0, 0, 0, -1])
    w_mid = np.zeros([2, 4])
    w_out = np.zeros([5])
    delta_w_out = np.zeros([5])
    delta_w_mid = np.zeros([2, 4])
    Err = []
    
    for j in range(1000):
        error = []
        for it in range(x_train.size):
            net_in = np.append(x_train[it], -1)
            real = y_train[it]
            
            for i in range(4):
                out_in[i] = sigmoid(sum(net_in * w_mid[:, i]))
            
            res = sigmoid(sum(out_in * w_out))
            error.append(abs(real - res))
            
            delta_w_out = yita * res * (1 - res) * (real - res) * out_in
            delta_w_out[4] = -yita * res * (1 - res) * (real - res)
            w_out = w_out + delta_w_out
            
            for i in range(4):
                delta_w_mid[:, i] = yita * out_in[i] * (1 - out_in[i]) * w_out[i] * res * (1 - res) * (real - res) * net_in
                delta_w_mid[1, i] = -yita * out_in[i] * (1 - out_in[i]) * w_out[i] * res * (1 - res) * (real - res)
            w_mid = w_mid + delta_w_mid
        
        Err.append(float(np.mean(error)))
    
    result['train_errors'] = Err
    
    error_te = []
    y_test_pred_scaled = []
    for it in range(x_test.size):
        net_in = np.append(x_test[it], -1)
        real = y_test[it]
        
        for i in range(4):
            out_in[i] = sigmoid(sum(net_in * w_mid[:, i]))
        
        res = sigmoid(sum(out_in * w_out))
        error_te.append(abs(real - res))
        y_test_pred_scaled.append(res)
    
    result['test_error'] = float(np.mean(error_te))
    result['y_test_actual'] = [float(y * (y.max() - y.min()) + y.min()) for y in y_test]
    result['y_test_pred'] = [float(y * (y.max() - y.min()) + y.min()) for y in y_test_pred_scaled]
    
    x_true = np.array(range(32))
    x_true = x_true[1:32]
    x_true_scaled = preprocessing.minmax_scale(x_true)
    
    predictions = []
    for it in range(31):
        net_in = np.append(x_true_scaled[it], -1)
        for i in range(4):
            out_in[i] = sigmoid(sum(net_in * w_mid[:, i]))
        res = sigmoid(sum(out_in * w_out))
        y_pre = res * (y.max() - y.min()) + y.min()
        predictions.append(float(y_pre))
    
    result['predictions'] = predictions
    result['prediction_days'] = list(range(1, 32))
    
    return result

@app.route('/')
def index():
    return render_template('index.html', products=products_list)

@app.route('/api/products')
def get_products():
    return jsonify(products_list)

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json()
    product_hash = data.get('product_hash')
    market_hash = data.get('market_hash')
    
    if not product_hash or not market_hash:
        return jsonify({'error': '缺少产品或市场参数'}), 400
    
    print(f"正在预测: 产品={product_hash[:12]}..., 市场={market_hash[:12]}...")
    
    try:
        result = train_and_predict(product_hash, market_hash)
        
        if result is None:
            return jsonify({'error': '未找到该产品的数据'}), 404
        
        print(f"预测完成: 数据量={result['data_count']}, 误差={result.get('test_error', 'N/A')}")
        return jsonify(result)
    except Exception as e:
        print(f"预测错误: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/batch_predict', methods=['POST'])
def batch_predict():
    data = request.get_json()
    selected_products = data.get('products', [])
    predict_all = data.get('predict_all', False)
    
    if predict_all:
        products_to_predict = products_list
    else:
        products_to_predict = [p for p in products_list if p['product_hash'] in selected_products]
    
    print(f"批量预测: 共 {len(products_to_predict)} 个产品")
    
    results = []
    total = len(products_to_predict)
    
    for idx, product in enumerate(products_to_predict):
        try:
            if (idx + 1) % 10 == 0:
                print(f"  进度: {idx+1}/{total}")
            
            result = train_and_predict(product['product_hash'], product['market_hash'])
            if result:
                summary = {
                    'product_hash': result['product_hash'],
                    'market_hash': result['market_hash'],
                    'product_display': result['product_display'],
                    'market_display': result['market_display'],
                    'data_count': result['data_count'],
                    'test_error': result['test_error'],
                    'all_prices_constant': result['all_prices_constant'],
                    'constant_price': result['constant_price'],
                    'avg_prediction': float(np.mean(result['predictions'])) if result['predictions'] else None,
                    'min_prediction': float(min(result['predictions'])) if result['predictions'] else None,
                    'max_prediction': float(max(result['predictions'])) if result['predictions'] else None
                }
                results.append(summary)
        except Exception as e:
            print(f"Error predicting {product['product_display']}: {e}")
            continue
    
    results.sort(key=lambda x: x['test_error'] if x['test_error'] is not None else float('inf'))
    
    print(f"批量预测完成: 成功 {len(results)} 个")
    return jsonify({'results': results, 'total': len(results)})

@app.route('/api/export_batch', methods=['POST'])
def export_batch():
    data = request.get_json()
    selected_products = data.get('products', [])
    predict_all = data.get('predict_all', False)
    export_format = data.get('format', 'csv')
    
    if predict_all:
        products_to_predict = products_list
    else:
        products_to_predict = [p for p in products_list if p['product_hash'] in selected_products]
    
    print(f"导出预测结果: 共 {len(products_to_predict)} 个产品")
    
    rows = []
    for product in products_to_predict:
        try:
            result = train_and_predict(product['product_hash'], product['market_hash'])
            if result:
                for day, pred in zip(result['prediction_days'], result['predictions']):
                    rows.append({
                        '产品类别': result['product_display'],
                        '市场': result['market_display'],
                        '数据量': result['data_count'],
                        '测试集误差': result['test_error'],
                        '预测日期（日）': day,
                        '预测价格': pred,
                        '价格是否恒定': '是' if result['all_prices_constant'] else '否'
                    })
        except Exception as e:
            print(f"Error predicting {product['product_display']}: {e}")
            continue
    
    df = pd.DataFrame(rows)
    
    output = io.BytesIO()
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    if export_format == 'excel':
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='预测结果')
        output.seek(0)
        filename = f'农产品价格预测结果_{timestamp}.xlsx'
        mimetype = 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    else:
        df.to_csv(output, index=False, encoding='utf-8-sig')
        output.seek(0)
        filename = f'农产品价格预测结果_{timestamp}.csv'
        mimetype = 'text/csv'
    
    print(f"导出完成: {len(rows)} 条记录")
    return send_file(
        output,
        mimetype=mimetype,
        as_attachment=True,
        download_name=filename
    )

if __name__ == '__main__':
    try:
        load_data()
    except Exception as e:
        print(f"数据加载失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\n启动Flask服务器...")
    print("访问地址: http://localhost:5000")
    print("=" * 60)
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
