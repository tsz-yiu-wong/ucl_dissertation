import os
import glob
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import classification_report
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.random_projection import GaussianRandomProjection
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
import joblib
from tqdm import tqdm
import contextlib
from datetime import datetime
from collections import Counter

# --- 配置 ---
# 降维配置
REDUCED_COMPONENTS = 64  # 进一步降低到64维以确保稳定性

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(CURRENT_DIR, 'dataset')
time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
MODEL_OUTPUT_DIR = os.path.join(CURRENT_DIR, 'models', time_str)

# --- 辅助工具 ---

@contextlib.contextmanager
def tqdm_joblib(tqdm_object):
    """
    一个上下文管理器，用于修补joblib以将其进度报告给给定的tqdm进度条。
    这使得tqdm可以为并行任务（如RandomizedSearchCV的fit）显示进度。
    """
    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield
    finally:
        joblib.parallel.BatchCompletionCallBack = old_callback
        tqdm_object.close()


# --- 数据加载与准备 ---

def load_and_prepare_data(data_dir):
    """
    加载所有Parquet文件，按时间排序并合并。
    """
    # 查找所有 Parquet 文件
    parquet_files = glob.glob(os.path.join(data_dir, '*.parquet'))
    # 按文件名（通常是日期）排序以确保时间顺序
    parquet_files.sort()
    
    if not parquet_files:
        raise FileNotFoundError(f"在目录 {data_dir} 中没有找到任何 .parquet 文件。")
        
    print(f"找到以下数据文件: {', '.join([os.path.basename(p) for p in parquet_files])}")

    df_list = [pd.read_parquet(file) for file in parquet_files]
    full_df = pd.concat(df_list, ignore_index=True)

    # 确保'time'列是datetime类型，并据此排序
    full_df['time'] = pd.to_datetime(full_df['time'])
    full_df = full_df.sort_values('time').reset_index(drop=True)
    
    print(f"数据加载完成，共 {len(full_df)} 条记录。")
    return full_df


def create_features_and_labels(df, target_label_col):
    """
    从DataFrame中创建特征矩阵X和目标向量y。
    """
    print("正在创建特征矩阵和标签...")
    
    # 创建DataFrame的副本以避免SettingWithCopyWarning
    df = df.copy()
    
    # 将news_vector和categories列中的列表/数组堆叠成二维numpy数组
    news_vectors_stack = np.vstack(df['news_vector'].values).astype(np.float64)
    categories_stack = np.vstack(df['categories'].values)

    # 处理sentiment特征 - 将POSITIVE/NEGATIVE转换为数值
    if 'sentiment' in df.columns:
        # POSITIVE -> 1, NEGATIVE -> 0
        sentiment_numeric = df['sentiment'].map({'POSITIVE': 1, 'NEGATIVE': 0}).fillna(0)
        sentiment_features = sentiment_numeric.values.reshape(-1, 1)
    else:
        # 如果sentiment列不存在，填充0
        sentiment_features = np.zeros((len(df), 1))

    # 市场特征（移除volume相关特征）
    market_feature_cols = [
        'price_usd', 'percent_change_1h', 'percent_change_24h',
        'percent_change_7d'
    ]
    # 确保列存在，如果不存在则填充0，避免出错
    for col in market_feature_cols:
        if col not in df.columns:
            df[col] = 0
            
    market_features = df[market_feature_cols].values
    
    # 将所有特征水平拼接
    X = np.hstack([news_vectors_stack, categories_stack, sentiment_features, market_features])
    
    # 提取z_8h数值并转换为3分类标签
    z_values = df[target_label_col]
    
    # 根据z值构建3分类标签
    # z <= -1: label = 0
    # -1 < z < 1: label = 1  
    # z >= 1: label = 2
    y = pd.Series(np.where(z_values <= -1, 0, 
                           np.where(z_values >= 1, 2, 1)), 
                  index=z_values.index)
    
    print(f"特征矩阵 X 的形状: {X.shape}")
    print(f"标签向量 y 的形状: {y.shape}")
    print(f"标签分布: {y.value_counts().sort_index()}")
    
    return X, y

# --- 主执行逻辑 ---

def main():
    """
    主训练流程。
    """
    print("--- 开始XGBoost模型训练流程 ---")
    
    # 确保模型输出目录存在
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

    # 1. 加载和准备数据
    try:
        all_data = load_and_prepare_data(DATA_DIR)
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return

    # 2. 按时间划分训练集和测试集 (80/20)
    split_point = int(len(all_data) * 0.8)
    train_df = all_data.iloc[:split_point]
    test_df = all_data.iloc[split_point:]

    print(f"训练集大小: {len(train_df)} | 测试集大小: {len(test_df)}")
    print(f"训练集时间范围: {train_df['time'].min()} to {train_df['time'].max()}")
    print(f"测试集时间范围: {test_df['time'].min()} to {test_df['time'].max()}")

    # 定义目标列
    TARGET_COLUMN = 'z_8h'
    print(f"\n--- 任务: 预测 {TARGET_COLUMN} ---")

    # 3. 创建特征和标签
    X_train, y_train = create_features_and_labels(train_df, TARGET_COLUMN)
    X_test, y_test = create_features_and_labels(test_df, TARGET_COLUMN)

    # 4. 暂时跳过降维以诊断警告问题
    print(f"\n跳过降维，直接使用原始特征...")
    print(f"特征矩阵形状 - 训练集: {X_train.shape}, 测试集: {X_test.shape}")
    
    # 检查数据中是否有异常值
    print("检查原始特征数据...")
    nan_count = np.isnan(X_train).sum()
    inf_count = np.isinf(X_train).sum()
    print(f"训练集 - NaN数量: {nan_count}, 无穷值数量: {inf_count}")
    
    if nan_count > 0 or inf_count > 0:
        print("清理数据异常值...")
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=1.0, neginf=-1.0)
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=1.0, neginf=-1.0)
    
    # --- 针对 'z_8h' 训练模型 ---
    # --- 动态标签映射，以适应数据中的实际类别 ---
    unique_labels_in_train = sorted(y_train.unique())
    num_classes = len(unique_labels_in_train)
    
    print(f"训练数据中发现的唯一标签: {unique_labels_in_train}")

    if num_classes < 2:
        print("错误: 训练数据中的类别少于2个。无法进行分类。")
        return

    # 基于发现的标签创建映射，确保它们是连续的整数 (0, 1, 2...)
    label_mapping = {label: i for i, label in enumerate(unique_labels_in_train)}
    y_train_mapped = y_train.map(label_mapping)
    y_test_mapped = y_test.map(label_mapping)
    
    print(f"动态标签映射: {label_mapping}")
    
    # --- 解决类别不平衡问题 ---
    print("\n计算样本权重以解决类别不平衡问题...")
    
    # 计算更激进的类别权重
    class_counts = Counter(y_train_mapped)
    total_samples = len(y_train_mapped)
    
    # 自定义权重策略：给极少数类更高权重
    custom_weights = {}
    for class_id, count in class_counts.items():
        # 使用平方反比例给少数类更高权重
        custom_weights[class_id] = (total_samples / (len(class_counts) * count)) ** 1.5
    
    print(f"类别分布: {dict(class_counts)}")
    print(f"自定义类别权重: {custom_weights}")
    
    # 应用权重到每个样本
    sample_weights = np.array([custom_weights[label] for label in y_train_mapped])
    print(f"样本权重范围: [{sample_weights.min():.4f}, {sample_weights.max():.4f}]")

    # 5. 超参数调优 (使用RandomizedSearchCV)
    print("\n开始超参数调优...")
    
    # 针对不平衡数据优化的参数网格
    param_grid = {
        'n_estimators': [300, 500, 800],  # 增加树的数量
        'max_depth': [4, 6, 8, 10],       # 适中的深度
        'learning_rate': [0.01, 0.05, 0.1], 
        'subsample': [0.7, 0.8, 0.9],     # 子采样防止过拟合
        'colsample_bytree': [0.7, 0.8, 0.9],
        'gamma': [0, 0.1, 0.2, 0.5, 1.0], # 增加正则化
        'min_child_weight': [1, 3, 5, 10], # 防止过拟合小类
        'reg_alpha': [0, 0.1, 0.5],       # L1正则化
        'reg_lambda': [1, 1.5, 2]         # L2正则化
    }
    
    # 使用时间序列交叉验证
    tscv = TimeSeriesSplit(n_splits=5)

    # --- 根据类别数量动态配置XGBoost分类器 ---
    if num_classes == 2:
        print(f"检测到 {num_classes} 个类别，使用 'binary:logistic' 目标函数。")
        xgb_clf = xgb.XGBClassifier(
            objective='binary:logistic',
            eval_metric='logloss'
        )
    else:
        print(f"检测到 {num_classes} 个类别，使用 'multi:softprob' 目标函数。")
        xgb_clf = xgb.XGBClassifier(
            objective='multi:softprob',
            eval_metric='mlogloss',
            num_class=num_classes
        )

    # 设置随机搜索
    random_search = RandomizedSearchCV(
        estimator=xgb_clf,
        param_distributions=param_grid,
        n_iter=30,  # 进一步增加迭代次数
        scoring='f1_macro',  # 改用macro F1，对少数类更友好
        cv=tscv,
        verbose=0,
        n_jobs=-1, 
        random_state=42
    )

    # 在训练数据上进行搜索，并使用tqdm显示进度条
    n_fits = random_search.n_iter * tscv.get_n_splits()
    with tqdm(total=n_fits, desc="超参数搜索中") as pbar:
        with tqdm_joblib(pbar):
            random_search.fit(
                X_train, 
                y_train_mapped,
                **{'sample_weight': sample_weights}  # 传递样本权重
            )

    print(f"\n最佳参数: {random_search.best_params_}")
    best_model = random_search.best_estimator_

    # 6. 在测试集上评估最佳模型
    print("\n--- 在测试集上评估最佳模型 ---")
    y_pred_mapped = best_model.predict(X_test)
    
    # 将预测结果映射回原始标签 (-1, 0, 1) 以便解读
    reverse_label_mapping = {v: k for k, v in label_mapping.items()}
    y_pred = pd.Series(y_pred_mapped).map(reverse_label_mapping)
    
    # 详细的预测分析
    print("\n=== 详细预测分析 ===")
    
    # 预测分布
    pred_counts = Counter(y_pred_mapped)
    true_counts = Counter(y_test.map(label_mapping))
    print(f"真实标签分布: {dict(true_counts)}")
    print(f"预测标签分布: {dict(pred_counts)}")
    
    # 混淆矩阵
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test.map(label_mapping), y_pred_mapped)
    print(f"\n混淆矩阵:")
    print("预测\\真实    0(下跌)  1(震荡)  2(上涨)")
    for i, row in enumerate(cm):
        label_name = ["0(下跌)", "1(震荡)", "2(上涨)"][i]
        print(f"{label_name:8s}  {row[0]:7d}  {row[1]:7d}  {row[2]:7d}")
    
    # 获取测试集中存在的所有标签用于生成报告
    report_labels = sorted(list(set(y_test.unique()) | set(y_pred.unique())))

    # 生成并打印分类报告
    report = classification_report(
        y_test, 
        y_pred, 
        labels=report_labels,
        target_names=[f"Class_{l}" for l in report_labels],
        digits=4,
        zero_division=0
    )
    print(f"\n分类报告:")
    print(report)
    
    # 计算每个类别的覆盖率
    print("\n=== 类别预测覆盖率 ===")
    for class_id in sorted(true_counts.keys()):
        true_count = true_counts.get(class_id, 0)
        pred_count = pred_counts.get(class_id, 0)
        coverage = pred_count / true_count if true_count > 0 else 0
        class_name = ["下跌", "震荡", "上涨"][class_id]
        print(f"类别{class_id}({class_name}): 真实{true_count}, 预测{pred_count}, 覆盖率{coverage:.2%}")

    # 7. 保存训练好的模型和标签映射
    model_filename = f'xgb_model_{TARGET_COLUMN}.joblib'
    model_path = os.path.join(MODEL_OUTPUT_DIR, model_filename)
    joblib.dump(best_model, model_path)
    print(f"模型已保存到: {model_path}")

    label_mapping_filename = f'label_mapping_{TARGET_COLUMN}.json'
    label_mapping_path = os.path.join(MODEL_OUTPUT_DIR, label_mapping_filename)
    joblib.dump(label_mapping, label_mapping_path)
    print(f"标签映射已保存到: {label_mapping_path}")
    
    # 保存PCA模型
    # pca_filename = f'dimensionality_reducer_{TARGET_COLUMN}.joblib'
    # pca_path = os.path.join(MODEL_OUTPUT_DIR, pca_filename)
    # joblib.dump(pca, pca_path)
    # print(f"降维模型已保存到: {pca_path}")
    
    # 保存news vector标准化器
    # scaler_filename = f'news_scaler_{TARGET_COLUMN}.joblib'
    # scaler_path = os.path.join(MODEL_OUTPUT_DIR, scaler_filename)
    # joblib.dump(news_scaler, scaler_path)
    # print(f"News vector标准化器已保存到: {scaler_path}")
    
    print("\n--- 训练流程完成 ---")


if __name__ == '__main__':
    main() 