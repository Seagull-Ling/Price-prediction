# -*- coding: utf-8 -*-
import os
import io
import sys
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from datetime import datetime

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CODE_PATH = os.path.join(BASE_DIR, '01.中间数据', '任务2-1 data_code.csv')
DATA_GP_PATH = os.path.join(BASE_DIR, '01.中间数据', '任务2-2 data_gp.csv')

data_code = None
data_gp = None
products_list = None

def load_data():
    global data_code, data_gp, products_list
    
    print(f"Loading data_code from: {DATA_CODE_PATH}")
    data_code = pd.read_csv(DATA_CODE_PATH, encoding='gbk')
    print(f"Loaded {len(data_code)} rows from data_code")
    
    print(f"Loading data_gp from: {DATA_GP_PATH}")
    data_gp = pd.read_csv(DATA_GP_PATH)
    print(f"Loaded {len(data_gp)} rows from data_gp")
    
    data_gp['数据发布时间'] = pd.to_datetime(data_gp['数据发布时间'])
    
    products_list = []
    seen = set()
    
    for idx, row in data_code.iterrows():
        product_name = row['农产品名称映射值']
        market_name = row['市场名称映射值']
        key = (product_name, market_name)
        
        if key not in seen:
            seen.add(key)
            products_list.append({
                'id': len(products_list),
                'product_name': product_name,
                'market_name': market_name
            })
    
    print(f"Total unique product-market combinations: {len(products_list)}")

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def train_and_predict(product_name, market_name):
    product_data = data_gp[
        (data_gp['农产品名称映射值'] == product_name) & 
        (data_gp['市场名称映射值'] == market_name)
    ].copy()
    
    if product_data.empty:
        return None
    
    product_data = product_data.drop_duplicates(subset='数据发布时间', keep='last')
    product_data = product_data.sort_values(by='数据发布时间', ascending=True)
    
    x = product_data['数据发布时间'].dt.day
    y = product_data['平均交易价格']
    
    def unique_cols(df):
        a = df.to_numpy()
        return (a[0] == a[1:]).all(0)
    
    result = {
        'product_name': product_name,
        'market_name': market_name,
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
    
    if unique_cols(y):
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
    product_name = data.get('product_name')
    market_name = data.get('market_name')
    
    if not product_name or not market_name:
        return jsonify({'error': '缺少产品名称或市场名称'}), 400
    
    result = train_and_predict(product_name, market_name)
    
    if result is None:
        return jsonify({'error': '未找到该产品的数据'}), 404
    
    return jsonify(result)

@app.route('/api/batch_predict', methods=['POST'])
def batch_predict():
    data = request.get_json()
    selected_products = data.get('products', [])
    predict_all = data.get('predict_all', False)
    
    if predict_all:
        products_to_predict = products_list
    else:
        products_to_predict = [p for p in products_list if p['product_name'] in selected_products]
    
    results = []
    for product in products_to_predict:
        try:
            result = train_and_predict(product['product_name'], product['market_name'])
            if result:
                summary = {
                    'product_name': result['product_name'],
                    'market_name': result['market_name'],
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
            print(f"Error predicting {product['product_name']}: {e}")
            continue
    
    results.sort(key=lambda x: x['test_error'] if x['test_error'] is not None else float('inf'))
    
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
        products_to_predict = [p for p in products_list if p['product_name'] in selected_products]
    
    rows = []
    for product in products_to_predict:
        try:
            result = train_and_predict(product['product_name'], product['market_name'])
            if result:
                for day, pred in zip(result['prediction_days'], result['predictions']):
                    rows.append({
                        '农产品名称映射值': result['product_name'],
                        '市场名称映射值': result['market_name'],
                        '数据量': result['data_count'],
                        '测试集误差': result['test_error'],
                        '预测日期（日）': day,
                        '预测价格': pred,
                        '价格是否恒定': '是' if result['all_prices_constant'] else '否'
                    })
        except Exception as e:
            print(f"Error predicting {product['product_name']}: {e}")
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
    
    return send_file(
        output,
        mimetype=mimetype,
        as_attachment=True,
        download_name=filename
    )

if __name__ == '__main__':
    print("=" * 50)
    print("农产品价格预测系统 - Flask Web应用")
    print("=" * 50)
    print("正在加载数据...")
    try:
        load_data()
        print(f"数据加载完成！共 {len(products_list)} 个产品组合")
    except Exception as e:
        print(f"数据加载失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("启动Flask服务器...")
    print("访问地址: http://localhost:5000")
    print("=" * 50)
    app.run(debug=False, host='0.0.0.0', port=5000)
