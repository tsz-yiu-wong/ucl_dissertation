import os
import glob
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import classification_report
import joblib
from tqdm import tqdm
import contextlib


# --- 配置 ---

# 假设此脚本位于 crypto/news/ 目录下, 项目根目录是其上两级
try:
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
except NameError:
    PROJECT_ROOT = os.getcwd()

# 数据输入和模型输出目录
DATA_DIR = os.path.join(PROJECT_ROOT, 'crypto', 'news')
MODEL_OUTPUT_DIR = os.path.join(DATA_DIR, 'models')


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
    
    # 将news_vector和categories列中的列表/数组堆叠成二维numpy数组
    news_vectors_stack = np.vstack(df['news_vector'].values)
    categories_stack = np.vstack(df['categories'].values)

    # 新增的市场特征
    market_feature_cols = [
        'price_usd', 'percent_change_1h', 'percent_change_24h',
        'percent_change_7d', 'volume_24h', 'volume_change_24h'
    ]
    # 确保列存在，如果不存在则填充0，避免出错
    for col in market_feature_cols:
        if col not in df.columns:
            df[col] = 0
            
    market_features = df[market_feature_cols].values
    
    # 将所有特征水平拼接
    X = np.hstack([news_vectors_stack, categories_stack, market_features])
    
    # 提取目标标签y
    y = df[target_label_col]
    
    print(f"特征矩阵 X 的形状: {X.shape}")
    print(f"标签向量 y 的形状: {y.shape}")
    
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

    # --- 针对 'sign_8h' 训练模型 ---
    TARGET_COLUMN = 'sign_8h'
    print(f"\n--- 任务: 预测 {TARGET_COLUMN} ---")

    # 3. 创建特征和标签
    X_train, y_train = create_features_and_labels(train_df, TARGET_COLUMN)
    X_test, y_test = create_features_and_labels(test_df, TARGET_COLUMN)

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
    
    # 4. 超参数调优 (使用RandomizedSearchCV)
    print("\n开始超参数调优...")
    
    param_grid = {
        'n_estimators': [100, 200, 500, 800],
        'max_depth': [3, 5, 7, 10],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
        'gamma': [0, 0.1, 0.2, 0.5],
        'min_child_weight': [1, 3, 5]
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
        n_iter=10,  # 减少迭代次数以便快速验证
        scoring='f1_weighted', # 我们关注F1分数，它平衡了精确率和召回率
        cv=tscv,
        verbose=0, # 关闭自带日志，使用tqdm
        n_jobs=-1, # 使用所有可用的CPU核心
        random_state=42
    )

    # 在训练数据上进行搜索，并使用tqdm显示进度条
    n_fits = random_search.n_iter * tscv.get_n_splits()
    with tqdm(total=n_fits, desc="超参数搜索中") as pbar:
        with tqdm_joblib(pbar):
            random_search.fit(X_train, y_train_mapped)

    print(f"\n最佳参数: {random_search.best_params_}")
    best_model = random_search.best_estimator_

    # 5. 在测试集上评估最佳模型
    print("\n--- 在测试集上评估最佳模型 ---")
    y_pred_mapped = best_model.predict(X_test)
    
    # 将预测结果映射回原始标签 (-1, 0, 1) 以便解读
    reverse_label_mapping = {v: k for k, v in label_mapping.items()}
    y_pred = pd.Series(y_pred_mapped).map(reverse_label_mapping)
    
    # 获取测试集中存在的所有标签用于生成报告
    report_labels = sorted(list(set(y_test.unique()) | set(y_pred.unique())))

    # 生成并打印分类报告
    report = classification_report(
        y_test, 
        y_pred, 
        labels=report_labels,
        target_names=[str(l) for l in report_labels],
        digits=4,
        zero_division=0 # 避免在 precision/recall 为0时产生警告
    )
    print(report)

    # 6. 保存训练好的模型和标签映射
    model_filename = f'xgb_model_{TARGET_COLUMN}.joblib'
    model_path = os.path.join(MODEL_OUTPUT_DIR, model_filename)
    joblib.dump(best_model, model_path)
    print(f"模型已保存到: {model_path}")

    label_mapping_filename = f'label_mapping_{TARGET_COLUMN}.json'
    label_mapping_path = os.path.join(MODEL_OUTPUT_DIR, label_mapping_filename)
    joblib.dump(label_mapping, label_mapping_path)
    print(f"标签映射已保存到: {label_mapping_path}")
    
    print("\n--- 训练流程完成 ---")


if __name__ == '__main__':
    main() 