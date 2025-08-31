import os
import glob
import json
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, auc
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

# --- 配置 ---
RETURN_TIME = 1
TARGET_PRECISION = 0.8 # 目标精度
PCA_COMPONENTS = 64 # PCA降维后的维度

# 假设此脚本位于 crypto/news/ 目录下, 项目根目录是其上两级
try:
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
except NameError:
    PROJECT_ROOT = os.getcwd()

# 数据输入和模型输出目录
DATA_DIR = os.path.join(PROJECT_ROOT, 'crypto', 'news')
time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
MODEL_OUTPUT_DIR = os.path.join(DATA_DIR, 'models', f"lgbm_{time_str}")


# --- 数据加载与准备 ---

def load_and_prepare_data(data_dir):
    """
    加载所有Parquet文件，按时间排序并合并。
    """
    parquet_files = glob.glob(os.path.join(data_dir, '*.parquet'))
    parquet_files.sort()
    
    if not parquet_files:
        raise FileNotFoundError(f"在目录 {data_dir} 中没有找到任何 .parquet 文件。")
        
    print(f"找到以下数据文件: {', '.join([os.path.basename(p) for p in parquet_files])}")

    df_list = [pd.read_parquet(file) for file in parquet_files]
    full_df = pd.concat(df_list, ignore_index=True)
    full_df['time'] = pd.to_datetime(full_df['time'])
    full_df = full_df.sort_values('time').reset_index(drop=True)
    
    print(f"数据加载完成，共 {len(full_df)} 条记录。")
    return full_df


def create_features_and_labels(df):
    """
    从DataFrame中创建多个特征组和目标向量y。
    """
    # 1. 文本嵌入特征
    news_vectors_stack = np.vstack(df['news_vector'].values)

    # 2. 类别特征
    categories_stack = np.vstack(df['categories'].values)
    
    # 3. 情绪特征
    if 'sentiment' not in df.columns:
        df['sentiment'] = 0
    sentiment_feature = df['sentiment'].map({'positive': 1, 'negative': 0}).fillna(0).values.reshape(-1, 1)

    # 4. 市场特征
    market_feature_cols = [
        'price_usd', 'percent_change_1h', 'percent_change_24h',
        'percent_change_7d'
    ]
    for col in market_feature_cols:
        if col not in df.columns:
            df[col] = 0
    market_features = df[market_feature_cols].values
    
    # 5. 标签
    label_col = f'sign_{RETURN_TIME}h'
    y = df[label_col].values
    
    return news_vectors_stack, categories_stack, sentiment_feature, market_features, y


# --- 绘图函数 ---

def plot_confusion_matrix(y_true, y_pred, labels, filepath, title='Confusion Matrix'):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.savefig(filepath)
    plt.close()
    print(f"混淆矩阵已保存到: {filepath}")

def plot_precision_recall_curve(y_true, y_scores, filepath):
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    area = auc(recall, precision)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f'P-R Curve (AUC = {area:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid(True)
    plt.savefig(filepath)
    plt.close()
    print(f"P-R曲线图已保存到: {filepath}")


# --- 主执行逻辑 ---

def main():
    print("--- 开始LightGBM模型训练流程 ---")
    
    # 1. 加载和准备数据
    try:
        all_data = load_and_prepare_data(DATA_DIR)
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return

    # 2. 按时间划分训练、验证和测试集 (70/10/20)
    train_val_split_point = int(len(all_data) * 0.7)
    val_test_split_point = int(len(all_data) * 0.8)
    
    train_df = all_data.iloc[:train_val_split_point].copy()
    val_df = all_data.iloc[train_val_split_point:val_test_split_point].copy()
    test_df = all_data.iloc[val_test_split_point:].copy()
    
    print(f"数据集划分 -> 训练集: {len(train_df)}, 验证集: {len(val_df)}, 测试集: {len(test_df)}")

    X_train_text, X_train_cat, X_train_senti, X_train_market, y_train = create_features_and_labels(train_df)
    X_val_text, X_val_cat, X_val_senti, X_val_market, y_val = create_features_and_labels(val_df)
    X_test_text, X_test_cat, X_test_senti, X_test_market, y_test = create_features_and_labels(test_df)

    # --- 特征工程 ---
    # 1. 标准化市场特征
    print("标准化市场特征...")
    scaler = StandardScaler()
    X_train_market_scaled = scaler.fit_transform(X_train_market)
    X_val_market_scaled = scaler.transform(X_val_market)
    X_test_market_scaled = scaler.transform(X_test_market)

    # 2. 对文本嵌入进行PCA降维
    print(f"对文本嵌入进行PCA降维 (1536 -> {PCA_COMPONENTS})...")
    pca = PCA(n_components=PCA_COMPONENTS, random_state=42)
    X_train_text_pca = pca.fit_transform(X_train_text)
    X_val_text_pca = pca.transform(X_val_text)
    X_test_text_pca = pca.transform(X_test_text)
    print(f"PCA解释方差比: {np.sum(pca.explained_variance_ratio_):.4f}")

    # 3. 合并所有处理过的特征
    print("合并所有特征...")
    X_train = np.hstack([X_train_text_pca, X_train_cat, X_train_senti, X_train_market_scaled])
    X_val = np.hstack([X_val_text_pca, X_val_cat, X_val_senti, X_val_market_scaled])
    X_test = np.hstack([X_test_text_pca, X_test_cat, X_test_senti, X_test_market_scaled])

    # 4. 计算类别权重
    neg_count = np.sum(y_train == -1)
    pos_count = np.sum(y_train == 1)
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1
    print(f"训练集中负类(-1): {neg_count}, 正类(1): {pos_count}")
    print(f"LightGBM scale_pos_weight 设置为: {scale_pos_weight:.2f}")

    # 5. 初始化并训练LightGBM模型
    print("\n--- 开始训练LightGBM模型 ---")
    lgbm = lgb.LGBMClassifier(
        objective='binary',
        metric='logloss',
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        colsample_bytree=0.8,
        subsample=0.8
    )

    lgbm.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric='logloss',
        callbacks=[lgb.early_stopping(100, verbose=True)]
    )
    
    # 6. 在验证集上寻找最佳阈值
    print(f"\n--- 在验证集上寻找Precision >={TARGET_PRECISION}的最佳阈值 ---")
    val_probs = lgbm.predict_proba(X_val)[:, 1] # 获取正类(1)的概率
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)

    best_threshold = 0.5
    best_f1 = 0
    found_threshold = False
    
    for i, threshold in enumerate(thresholds):
        if precisions[i] >= TARGET_PRECISION:
            f1 = 2 * (precisions[i] * recalls[i]) / (precisions[i] + recalls[i])
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
                found_threshold = True
    
    if found_threshold:
        print(f"找到满足Precision>={TARGET_PRECISION}的最佳阈值: {best_threshold:.4f} (F1: {best_f1:.4f})")
    else:
        print(f"警告: 未找到满足Precision>={TARGET_PRECISION}的阈值。将使用默认阈值 0.5。")
        best_threshold = 0.5

    # 7. 在测试集上使用最佳阈值评估模型
    print("\n--- 在测试集上评估最佳模型 (使用调优后的阈值) ---")
    test_probs = lgbm.predict_proba(X_test)[:, 1]
    y_pred_tuned = (test_probs >= best_threshold).astype(int)
    y_pred_tuned[y_pred_tuned == 0] = -1 # 将0映射回-1
    
    report_labels = sorted(list(set(y_test)))
    
    report = classification_report(
        y_test, 
        y_pred_tuned, 
        labels=report_labels,
        target_names=[str(l) for l in report_labels],
        digits=4,
        zero_division=0
    )
    print(report)

    # 8. 保存所有产物
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    
    # 保存模型
    model_filename = f'lgbm_model_sign_{RETURN_TIME}h.lgb'
    model_path = os.path.join(MODEL_OUTPUT_DIR, model_filename)
    lgbm.booster_.save_model(model_path)
    print(f"模型已保存到: {model_path}")

    # 保存Scaler
    scaler_filename = f'market_features_scaler_{RETURN_TIME}h.joblib'
    scaler_path = os.path.join(MODEL_OUTPUT_DIR, scaler_filename)
    joblib.dump(scaler, scaler_path)
    print(f"特征缩放器已保存到: {scaler_path}")
    
    # 保存PCA模型
    pca_filename = f'text_embedding_pca_{RETURN_TIME}h.joblib'
    pca_path = os.path.join(MODEL_OUTPUT_DIR, pca_filename)
    joblib.dump(pca, pca_path)
    print(f"PCA模型已保存到: {pca_path}")

    # 保存最佳阈值
    threshold_path = os.path.join(MODEL_OUTPUT_DIR, 'best_threshold.json')
    with open(threshold_path, 'w') as f:
        json.dump({'best_threshold': best_threshold}, f)
    print(f"最佳阈值已保存到: {threshold_path}")

    # 绘制并保存混淆矩阵
    cm_filename = f'confusion_matrix_tuned_sign_{RETURN_TIME}h.png'
    cm_path = os.path.join(MODEL_OUTPUT_DIR, cm_filename)
    plot_confusion_matrix(y_test, y_pred_tuned, report_labels, cm_path, title=f'Confusion Matrix (Threshold={best_threshold:.4f})')

    # 绘制并保存P-R曲线
    pr_filename = f'pr_curve_sign_{RETURN_TIME}h.png'
    pr_path = os.path.join(MODEL_OUTPUT_DIR, pr_filename)
    plot_precision_recall_curve(y_test, test_probs, pr_path)


if __name__ == '__main__':
    main() 