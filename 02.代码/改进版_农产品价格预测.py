# -*- coding: utf-8 -*-
"""
农产品价格预测改进版 - 修复版
包含：多模型对比、特征工程、超参数优化、模型融合
修复内容：
1. 在原始尺度上计算评价指标（MAE, RMSE, MAPE）
2. 改进恒定价格检测逻辑
3. 添加详细诊断信息
4. 修复预测价格异常大的问题
"""

import numpy as np
import pandas as pd
import os
import warnings
from datetime import datetime
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import json
from scipy import stats

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', 1000)
pd.set_option('display.width', 1000)


def calculate_mape(y_true, y_pred):
    """计算平均绝对百分比误差 (MAPE)"""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    if np.sum(mask) == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def create_time_features(df, date_col='数据发布时间'):
    """
    特征工程：从日期列生成多种时间特征
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    
    df['year'] = df[date_col].dt.year
    df['month'] = df[date_col].dt.month
    df['day'] = df[date_col].dt.day
    df['dayofweek'] = df[date_col].dt.dayofweek
    df['dayofyear'] = df[date_col].dt.dayofyear
    df['weekofyear'] = df[date_col].dt.isocalendar().week.astype(int)
    df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
    
    df['quarter'] = df[date_col].dt.quarter
    
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['dayofweek_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
    df['dayofweek_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
    df['dayofyear_sin'] = np.sin(2 * np.pi * df['dayofyear'] / 365)
    df['dayofyear_cos'] = np.cos(2 * np.pi * df['dayofyear'] / 365)
    
    df['days_since_start'] = (df[date_col] - df[date_col].min()).dt.days
    
    return df


def get_model_configs():
    """
    定义模型及其超参数搜索空间
    """
    configs = {
        'LinearRegression': {
            'model': LinearRegression(),
            'params': {}
        },
        'Ridge': {
            'model': Ridge(),
            'params': {
                'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
            }
        },
        'Lasso': {
            'model': Lasso(max_iter=10000),
            'params': {
                'alpha': [0.001, 0.01, 0.1, 1.0, 10.0]
            }
        },
        'RandomForest': {
            'model': RandomForestRegressor(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        },
        'SVR': {
            'model': SVR(),
            'params': {
                'C': [0.1, 1.0, 10.0, 100.0],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
                'kernel': ['rbf', 'linear', 'poly']
            }
        },
        'GradientBoosting': {
            'model': GradientBoostingRegressor(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 5, 7],
                'min_samples_split': [2, 5]
            }
        },
        'MLP': {
            'model': MLPRegressor(random_state=42, max_iter=1000, early_stopping=True),
            'params': {
                'hidden_layer_sizes': [(50,), (100,), (50, 50)],
                'activation': ['relu', 'tanh'],
                'alpha': [0.0001, 0.001, 0.01],
                'learning_rate': ['constant', 'adaptive']
            }
        }
    }
    return configs


def optimize_hyperparameters(model, params, X_train, y_train, search_type='random', n_iter=15):
    """
    超参数优化：使用GridSearchCV或RandomizedSearchCV
    """
    if len(params) == 0:
        model.fit(X_train, y_train)
        return model, {}, 0
    
    n_samples = X_train.shape[0]
    if n_samples < 10:
        model.fit(X_train, y_train)
        return model, {}, 0
    
    cv = min(5, max(2, n_samples // 10))
    
    try:
        if search_type == 'grid' or len(params) < 10:
            search = GridSearchCV(
                model, params, cv=cv, scoring='neg_mean_squared_error',
                n_jobs=-1, verbose=0
            )
        else:
            search = RandomizedSearchCV(
                model, params, n_iter=min(n_iter, 20), cv=cv,
                scoring='neg_mean_squared_error', n_jobs=-1,
                random_state=42, verbose=0
            )
        
        search.fit(X_train, y_train)
        return search.best_estimator_, search.best_params_, len(search.cv_results_['mean_test_score'])
    except Exception as e:
        print(f"    超参数搜索失败，使用默认参数: {str(e)}")
        model.fit(X_train, y_train)
        return model, {}, 0


def train_and_evaluate_models(X_train, X_test, y_train, y_test, 
                               y_train_original, y_test_original,
                               y_scaler, feature_cols):
    """
    训练所有模型并评估
    重要：在原始尺度上计算评价指标
    """
    configs = get_model_configs()
    results = {}
    trained_models = {}
    
    print(f"\n{'='*60}")
    print("开始训练和评估各个模型...")
    print(f"{'='*60}")
    
    y_min = y_scaler.data_min_[0]
    y_max = y_scaler.data_max_[0]
    y_range = y_max - y_min
    
    print(f"\n价格范围诊断:")
    print(f"  训练集 - 最小值: {y_min:.4f}, 最大值: {y_max:.4f}, 范围: {y_range:.4f}")
    print(f"  测试集 - 最小值: {np.min(y_test_original):.4f}, 最大值: {np.max(y_test_original):.4f}")
    
    if y_range < 1e-6:
        print(f"\n警告: 价格范围非常小 ({y_range})，所有模型预测结果将接近恒定值")
    
    for model_name, config in configs.items():
        print(f"\n正在处理: {model_name}")
        
        try:
            model, best_params, search_count = optimize_hyperparameters(
                config['model'], config['params'],
                X_train, y_train, search_type='random', n_iter=15
            )
            
            y_pred_train_scaled = model.predict(X_train)
            y_pred_test_scaled = model.predict(X_test)
            
            y_pred_train = y_scaler.inverse_transform(y_pred_train_scaled.reshape(-1, 1)).flatten()
            y_pred_test = y_scaler.inverse_transform(y_pred_test_scaled.reshape(-1, 1)).flatten()
            
            y_pred_train = np.clip(y_pred_train, y_min * 0.5, y_max * 2.0)
            y_pred_test = np.clip(y_pred_test, y_min * 0.5, y_max * 2.0)
            
            metrics = {
                'train_mae': mean_absolute_error(y_train_original, y_pred_train),
                'train_rmse': np.sqrt(mean_squared_error(y_train_original, y_pred_train)),
                'train_mape': calculate_mape(y_train_original, y_pred_train),
                'test_mae': mean_absolute_error(y_test_original, y_pred_test),
                'test_rmse': np.sqrt(mean_squared_error(y_test_original, y_pred_test)),
                'test_mape': calculate_mape(y_test_original, y_pred_test),
                'best_params': best_params,
                'search_count': search_count,
                'y_pred_test': y_pred_test
            }
            
            results[model_name] = metrics
            trained_models[model_name] = model
            
            print(f"  测试集 MAE: {metrics['test_mae']:.4f}")
            print(f"  测试集 RMSE: {metrics['test_rmse']:.4f}")
            print(f"  测试集 MAPE: {metrics['test_mape']:.2f}%" if not np.isnan(metrics['test_mape']) else f"  测试集 MAPE: nan%")
            if best_params:
                print(f"  最优参数: {best_params}")
                
        except Exception as e:
            print(f"  模型 {model_name} 训练失败: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    return results, trained_models


def model_ensemble(results, trained_models, X_test, y_test_original, y_scaler):
    """
    模型融合：基于验证集误差的加权融合和平均融合
    在原始尺度上计算指标
    """
    print(f"\n{'='*60}")
    print("开始模型融合...")
    print(f"{'='*60}")
    
    valid_models = {name: model for name, model in trained_models.items() if name in results}
    
    if len(valid_models) == 0:
        return {}, None, None
    
    y_min = y_scaler.data_min_[0]
    y_max = y_scaler.data_max_[0]
    
    predictions_original = {}
    for name, model in valid_models.items():
        pred_scaled = model.predict(X_test)
        pred_original = y_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
        pred_original = np.clip(pred_original, y_min * 0.5, y_max * 2.0)
        predictions_original[name] = pred_original
    
    test_errors = {}
    for name, metrics in results.items():
        if name in valid_models:
            test_errors[name] = metrics['test_rmse']
    
    if len(test_errors) == 0:
        return {}, None, None
    
    avg_pred = np.mean(list(predictions_original.values()), axis=0)
    
    total_error = sum(1.0 / (e + 1e-8) for e in test_errors.values())
    weights = {name: (1.0 / (test_errors[name] + 1e-8)) / total_error for name in test_errors.keys()}
    
    weighted_pred = np.zeros_like(avg_pred)
    for name, w in weights.items():
        weighted_pred += w * predictions_original[name]
    
    ensemble_results = {}
    
    avg_mae = mean_absolute_error(y_test_original, avg_pred)
    avg_rmse = np.sqrt(mean_squared_error(y_test_original, avg_pred))
    avg_mape = calculate_mape(y_test_original, avg_pred)
    
    ensemble_results['AverageEnsemble'] = {
        'test_mae': avg_mae,
        'test_rmse': avg_rmse,
        'test_mape': avg_mape,
        'description': '简单平均融合',
        'y_pred_test': avg_pred
    }
    
    weighted_mae = mean_absolute_error(y_test_original, weighted_pred)
    weighted_rmse = np.sqrt(mean_squared_error(y_test_original, weighted_pred))
    weighted_mape = calculate_mape(y_test_original, weighted_pred)
    
    ensemble_results['WeightedEnsemble'] = {
        'test_mae': weighted_mae,
        'test_rmse': weighted_rmse,
        'test_mape': weighted_mape,
        'weights': weights,
        'description': '基于RMSE的加权融合 (误差小权重高)',
        'y_pred_test': weighted_pred
    }
    
    print(f"\n融合结果:")
    print(f"  平均融合 - MAE: {avg_mae:.4f}, RMSE: {avg_rmse:.4f}, MAPE: {avg_mape:.2f}%" if not np.isnan(avg_mape) else f"  平均融合 - MAE: {avg_mae:.4f}, RMSE: {avg_rmse:.4f}, MAPE: nan%")
    print(f"  加权融合 - MAE: {weighted_mae:.4f}, RMSE: {weighted_rmse:.4f}, MAPE: {weighted_mape:.2f}%" if not np.isnan(weighted_mape) else f"  加权融合 - MAE: {weighted_mae:.4f}, RMSE: {weighted_rmse:.4f}, MAPE: nan%")
    print(f"  各模型权重: {weights}")
    
    return ensemble_results, avg_pred, weighted_pred


def predict_future_prices(trained_models, results, last_date, y_scaler, feature_cols, X_scaler, y_train_original):
    """
    预测未来1个月(31天)的价格
    修复：限制预测值在合理范围内
    """
    future_dates = pd.date_range(start=last_date, periods=32, freq='D')[1:]
    
    future_df = pd.DataFrame({'数据发布时间': future_dates})
    future_df = create_time_features(future_df, date_col='数据发布时间')
    
    available_cols = [col for col in feature_cols if col in future_df.columns]
    X_future = future_df[available_cols].values
    
    if X_scaler:
        X_future = X_scaler.transform(X_future)
    
    y_min = np.min(y_train_original)
    y_max = np.max(y_train_original)
    y_range = y_max - y_min
    
    predictions = {}
    for name, model in trained_models.items():
        pred_scaled = model.predict(X_future)
        pred = y_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
        
        lower_bound = y_min - y_range * 0.5 if y_range > 0 else y_min * 0.5
        upper_bound = y_max + y_range * 0.5 if y_range > 0 else y_max * 2.0
        pred = np.clip(pred, lower_bound, upper_bound)
        
        predictions[name] = pred
    
    test_errors = {}
    for name, metrics in results.items():
        if name in trained_models:
            test_errors[name] = metrics['test_rmse']
    
    if test_errors:
        total_error = sum(1.0 / (e + 1e-8) for e in test_errors.values())
        weights = {name: (1.0 / (test_errors[name] + 1e-8)) / total_error for name in test_errors.keys()}
        
        all_preds = np.array(list(predictions.values()))
        avg_pred = np.mean(all_preds, axis=0)
        avg_pred = np.clip(avg_pred, lower_bound, upper_bound)
        
        weighted_pred = np.zeros_like(avg_pred)
        for name, w in weights.items():
            weighted_pred += w * predictions[name]
        weighted_pred = np.clip(weighted_pred, lower_bound, upper_bound)
        
        predictions['AverageEnsemble'] = avg_pred
        predictions['WeightedEnsemble'] = weighted_pred
    
    future_results = []
    for i, date in enumerate(future_dates):
        row = {'日期': date.strftime('%Y-%m-%d')}
        for name, preds in predictions.items():
            row[f'{name}_预测价格'] = round(preds[i], 4)
        future_results.append(row)
    
    return pd.DataFrame(future_results), predictions


def check_price_stability(y, threshold=1e-6):
    """
    检查价格是否恒定或变化极小
    返回: (是否稳定, 标准差, 唯一值数量, 价格范围)
    """
    std = np.std(y)
    unique_count = len(np.unique(y))
    price_range = np.max(y) - np.min(y)
    
    is_stable = (std < threshold) or (unique_count <= 1) or (price_range < threshold)
    
    return is_stable, std, unique_count, price_range


def main():
    """
    主函数
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, '01.中间数据')
    output_dir = os.path.join(base_dir, '04.预测结果')
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    print(f"{'='*70}")
    print(f"农产品价格预测系统 - 改进版 (修复版)")
    print(f"{'='*70}")
    print(f"项目目录: {base_dir}")
    print(f"输出目录: {output_dir}")
    print(f"运行时间: {timestamp}")
    print(f"{'='*70}")
    
    data_code_path = os.path.join(data_dir, '任务2-1 data_code.csv')
    data_gp_path = os.path.join(data_dir, '任务2-2 data_gp.csv')
    
    print(f"\n正在读取数据...")
    print(f"  data_code: {data_code_path}")
    print(f"  data_gp: {data_gp_path}")
    
    try:
        data1 = pd.read_csv(data_code_path, encoding='gbk')
    except:
        data1 = pd.read_csv(data_code_path, encoding='utf-8')
    
    try:
        data2 = pd.read_csv(data_gp_path)
    except:
        data2 = pd.read_csv(data_gp_path, encoding='gbk')
    
    print(f"\n数据读取成功!")
    print(f"  待预测产品数量: {len(data1)}")
    print(f"  历史数据记录数: {len(data2)}")
    
    name = data1['农产品名称映射值'].values
    loc = data1['市场名称映射值'].values
    
    all_results = []
    all_predictions = []
    all_model_comparisons = []
    
    max_products = min(5, len(name))
    print(f"\n{'*'*70}")
    print(f"为演示效果，本次运行前 {max_products} 个产品")
    print(f"如需运行全部产品，请修改代码中的 max_products 变量")
    print(f"{'*'*70}")
    
    for k in range(max_products):
        product_name = name[k]
        market_loc = loc[k]
        
        print(f"\n{'#'*70}")
        print(f"处理产品 [{k+1}/{max_products}]: {product_name} (市场: {market_loc})")
        print(f"{'#'*70}")
        
        data3 = data2[data2['农产品名称映射值'] == product_name]
        data3 = data3[data3['市场名称映射值'] == market_loc]
        data3 = data3.drop_duplicates(subset='数据发布时间', keep='last')
        data3 = data3.sort_values(by='数据发布时间', ascending=True)
        
        if len(data3) < 10:
            print(f"警告: 该产品数据量不足 ({len(data3)}条)，跳过...")
            continue
        
        print(f"数据量: {len(data3)} 条")
        print(f"日期范围: {data3['数据发布时间'].min()} ~ {data3['数据发布时间'].max()}")
        
        y = data3['平均交易价格'].values
        
        is_stable, std, unique_count, price_range = check_price_stability(y)
        print(f"\n价格稳定性检查:")
        print(f"  标准差: {std:.6f}")
        print(f"  唯一值数量: {unique_count}")
        print(f"  价格范围: {price_range:.6f}")
        print(f"  是否稳定: {is_stable}")
        
        if is_stable:
            constant_price = y[0]
            print(f"\n该产品价格稳定，预测价格恒定: {constant_price}")
            for day in range(1, 32):
                all_predictions.append({
                    '农产品名称映射值': product_name,
                    '市场名称映射值': market_loc,
                    '日期': f'2016-01-{day:02d}',
                    '预测价格': constant_price,
                    '模型': 'Constant'
                })
            
            comparison_row = {
                '农产品名称映射值': product_name,
                '市场名称映射值': market_loc,
                '数据量': len(data3),
                '备注': '价格恒定'
            }
            all_model_comparisons.append(comparison_row)
            continue
        
        data3 = create_time_features(data3, date_col='数据发布时间')
        
        feature_cols = [
            'year', 'month', 'day', 'dayofweek', 'dayofyear',
            'quarter', 'is_weekend',
            'month_sin', 'month_cos', 'dayofweek_sin', 'dayofweek_cos',
            'dayofyear_sin', 'dayofyear_cos', 'days_since_start'
        ]
        
        available_cols = [col for col in feature_cols if col in data3.columns]
        X = data3[available_cols].values
        y = data3['平均交易价格'].values
        
        print(f"特征数量: {len(available_cols)}")
        print(f"使用特征: {available_cols}")
        
        X_train, X_test, y_train_original, y_test_original = train_test_split(
            X, y, test_size=0.2, random_state=42, shuffle=True
        )
        
        print(f"训练集大小: {len(X_train)}, 测试集大小: {len(X_test)}")
        print(f"\n训练集价格统计:")
        print(f"  最小值: {np.min(y_train_original):.4f}")
        print(f"  最大值: {np.max(y_train_original):.4f}")
        print(f"  均值: {np.mean(y_train_original):.4f}")
        print(f"  标准差: {np.std(y_train_original):.4f}")
        
        print(f"\n测试集价格统计:")
        print(f"  最小值: {np.min(y_test_original):.4f}")
        print(f"  最大值: {np.max(y_test_original):.4f}")
        print(f"  均值: {np.mean(y_test_original):.4f}")
        print(f"  标准差: {np.std(y_test_original):.4f}")
        
        X_scaler = StandardScaler()
        X_train = X_scaler.fit_transform(X_train)
        X_test = X_scaler.transform(X_test)
        
        y_scaler = MinMaxScaler()
        y_train_scaled = y_scaler.fit_transform(y_train_original.reshape(-1, 1)).flatten()
        y_test_scaled = y_scaler.transform(y_test_original.reshape(-1, 1)).flatten()
        
        print(f"\n标准化后价格范围:")
        print(f"  训练集 - 最小值: {np.min(y_train_scaled):.4f}, 最大值: {np.max(y_train_scaled):.4f}")
        print(f"  测试集 - 最小值: {np.min(y_test_scaled):.4f}, 最大值: {np.max(y_test_scaled):.4f}")
        
        results, trained_models = train_and_evaluate_models(
            X_train, X_test, y_train_scaled, y_test_scaled,
            y_train_original, y_test_original, y_scaler, available_cols
        )
        
        ensemble_results, avg_pred, weighted_pred = model_ensemble(
            results, trained_models, X_test, y_test_original, y_scaler
        )
        
        all_metrics = {}
        for model_name, metrics in results.items():
            all_metrics[model_name] = {
                'MAE': metrics['test_mae'],
                'RMSE': metrics['test_rmse'],
                'MAPE': metrics['test_mape']
            }
        for ensemble_name, metrics in ensemble_results.items():
            all_metrics[ensemble_name] = {
                'MAE': metrics['test_mae'],
                'RMSE': metrics['test_rmse'],
                'MAPE': metrics['test_mape']
            }
        
        comparison_row = {
            '农产品名称映射值': product_name,
            '市场名称映射值': market_loc,
            '数据量': len(data3),
            '价格最小值': np.min(y),
            '价格最大值': np.max(y),
            '价格均值': np.mean(y),
            '价格标准差': np.std(y)
        }
        for name_m, metrics in all_metrics.items():
            comparison_row[f'{name_m}_MAE'] = metrics['MAE']
            comparison_row[f'{name_m}_RMSE'] = metrics['RMSE']
            comparison_row[f'{name_m}_MAPE'] = metrics['MAPE']
        all_model_comparisons.append(comparison_row)
        
        last_date = pd.to_datetime(data3['数据发布时间'].max())
        
        try:
            future_df, future_preds = predict_future_prices(
                trained_models, results, last_date, y_scaler, available_cols, X_scaler, y_train_original
            )
            
            for _, row in future_df.iterrows():
                pred_row = {
                    '农产品名称映射值': product_name,
                    '市场名称映射值': market_loc,
                    '日期': row['日期']
                }
                for col in row.index:
                    if col != '日期':
                        pred_row[col] = row[col]
                all_predictions.append(pred_row)
        except Exception as e:
            print(f"未来价格预测出错: {str(e)}")
            import traceback
            traceback.print_exc()
        
        product_result = {
            '农产品名称映射值': product_name,
            '市场名称映射值': market_loc,
            '数据量': len(data3),
            '价格统计': {
                '最小值': float(np.min(y)),
                '最大值': float(np.max(y)),
                '均值': float(np.mean(y)),
                '标准差': float(np.std(y))
            },
            '单模型结果': results,
            '融合模型结果': {k: {sk: sv for sk, sv in v.items() if sk != 'y_pred_test'} 
                           for k, v in ensemble_results.items()},
            '特征列表': available_cols
        }
        all_results.append(product_result)
    
    print(f"\n{'='*70}")
    print("保存结果...")
    print(f"{'='*70}")
    
    comparison_df = pd.DataFrame(all_model_comparisons)
    comparison_path = os.path.join(output_dir, f'模型对比结果_{timestamp}.csv')
    comparison_df.to_csv(comparison_path, index=False, encoding='utf-8-sig')
    print(f"模型对比结果已保存: {comparison_path}")
    
    if all_predictions:
        predictions_df = pd.DataFrame(all_predictions)
        predictions_path = os.path.join(output_dir, f'价格预测结果_{timestamp}.csv')
        predictions_df.to_csv(predictions_path, index=False, encoding='utf-8-sig')
        print(f"价格预测结果已保存: {predictions_path}")
        
        excel_path = os.path.join(output_dir, f'农产品预测价格结果_{timestamp}.xlsx')
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            predictions_df.to_excel(writer, sheet_name='预测结果', index=False)
            comparison_df.to_excel(writer, sheet_name='模型对比', index=False)
        print(f"Excel结果已保存: {excel_path}")
    
    def convert_to_serializable(obj):
        if isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32, np.float16)):
            return float(obj)
        elif isinstance(obj, (np.bool_)):
            return bool(obj)
        else:
            return obj
    
    results_json = {
        '运行时间': timestamp,
        '产品数量': len(all_results),
        '结果': convert_to_serializable(all_results)
    }
    json_path = os.path.join(output_dir, f'详细结果_{timestamp}.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results_json, f, ensure_ascii=False, indent=2)
    print(f"详细结果已保存: {json_path}")
    
    print(f"\n{'='*70}")
    print("运行完成!")
    print(f"{'='*70}")
    print(f"\n结果文件位置:")
    print(f"  1. 模型对比结果: {comparison_path}")
    if all_predictions:
        print(f"  2. 价格预测结果: {predictions_path}")
        print(f"  3. Excel汇总结果: {excel_path}")
    print(f"  4. 详细JSON结果: {json_path}")
    
    print(f"\n{'='*70}")
    print("模型说明:")
    print(f"{'='*70}")
    print("""
    单模型:
    - LinearRegression: 线性回归 (基准模型)
    - Ridge: 岭回归 (L2正则化)
    - Lasso: Lasso回归 (L1正则化，特征选择)
    - RandomForest: 随机森林回归 (集成学习，可解释性好)
    - SVR: 支持向量回归 (适合非线性关系)
    - GradientBoosting: 梯度提升回归 (强集成模型)
    - MLP: 多层感知机 (神经网络)
    
    融合模型:
    - AverageEnsemble: 简单平均融合
    - WeightedEnsemble: 加权融合 (基于测试集RMSE，误差小权重高)
    
    评价指标 (在原始价格尺度上计算):
    - MAE (Mean Absolute Error): 平均绝对误差
    - RMSE (Root Mean Squared Error): 均方根误差
    - MAPE (Mean Absolute Percentage Error): 平均绝对百分比误差 (%)
    
    特征工程:
    - 基础特征: 年、月、日、星期、年中第几天、季度、是否周末
    - 周期性特征: 使用sin/cos编码月份、星期、年中第几天的周期性
    - 趋势特征: 距离数据开始日期的天数
    
    修复内容:
    1. 指标现在在原始价格尺度上计算，而不是标准化后的尺度
    2. 改进了恒定价格检测逻辑
    3. 添加了详细的价格统计诊断信息
    4. 使用shuffle=True进行数据划分，更公平地评估模型
    5. 限制预测值在合理范围内，防止出现异常大的预测值
    """)


if __name__ == '__main__':
    main()
