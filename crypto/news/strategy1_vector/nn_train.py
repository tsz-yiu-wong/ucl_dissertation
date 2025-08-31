import os
import glob
import json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, auc, precision_score, recall_score, f1_score
import joblib
from tqdm import tqdm
import copy
from sklearn.preprocessing import StandardScaler
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import random
from sklearn.utils import resample

# --- 配置 ---
RETURN_TIME = 8
TARGET_PRECISION = 0.8 # 目标精度

# --- 路径配置 ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(CURRENT_DIR, 'dataset')
time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
MODEL_OUTPUT_DIR = os.path.join(CURRENT_DIR, 'models', time_str)

# --- PyTorch & 训练配置 ---
BATCH_SIZE = 256
EPOCHS = 200
LEARNING_RATE = 0.001  # 提高学习率
DROPOUT_RATE = 0.5     # 降低dropout率
PATIENCE = 15          # 增加耐心值
WEIGHT_DECAY = 1e-4    # 降低权重衰减
# 类别特征embedding维度
CAT_EMBEDDING_DIM = 32
# one-hot类别特征数量
NUM_CATEGORIES = 11
# 是否使用重采样平衡数据
USE_RESAMPLING = True


def set_seed(seed=42):
    """设置所有随机种子以确保结果可重复"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # 对于MPS设备
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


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
    从DataFrame中创建特征矩阵X和目标向量y。
    返回多个特征组以供多分支模型使用。
    """
    # 1. 文本嵌入特征
    news_vectors_stack = np.vstack(df['news_vector'].values)

    # 2. 类别特征 (保留multi-hot向量)
    categories_stack = np.vstack(df['categories'].values)
    # categories_indices = np.argmax(categories_stack, axis=1) # 不再转换为索引
    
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
    
    # 5. 合并其他特征 (情绪 + 市场)
    other_features = np.hstack([sentiment_feature, market_features])

    # 6. 标签 (基于z-score创建三分类标签)
    z_score_col = f'z_{RETURN_TIME}h'
    if z_score_col not in df.columns:
        raise ValueError(f"错误: 在DataFrame中未找到标签列 '{z_score_col}'。")

    def map_z_to_label(z):
        if z <= -1:
            return 0  # 下跌
        elif z >= 1:
            return 2  # 上涨
        else:  # -1 < z < 1
            return 1  # 震荡

    y = df[z_score_col].apply(map_z_to_label).values
    
    return news_vectors_stack, categories_stack, other_features, y


def balance_dataset_by_resampling(X_text, X_cat, X_other, y):
    """
    使用重采样技术平衡数据集的类别分布
    """
    unique_labels, counts = np.unique(y, return_counts=True)
    max_count = max(counts)
    
    print(f"重采样前类别分布: {dict(zip(unique_labels, counts))}")
    
    # 为每个类别创建平衡的数据
    X_text_balanced = []
    X_cat_balanced = []
    X_other_balanced = []
    y_balanced = []
    
    for label in unique_labels:
        # 获取当前类别的索引
        class_indices = np.where(y == label)[0]
        
        # 当前类别的数据
        X_text_class = X_text[class_indices]
        X_cat_class = X_cat[class_indices]
        X_other_class = X_other[class_indices]
        y_class = y[class_indices]
        
        # 如果样本数少于最大数量，进行上采样
        if len(class_indices) < max_count:
            # 创建DataFrame以便使用resample
            class_df = pd.DataFrame({
                'index': class_indices,
                'label': y_class
            })
            
            # 上采样
            upsampled_df = resample(class_df, 
                                  replace=True,
                                  n_samples=max_count,
                                  random_state=42)
            
            # 获取上采样后的索引
            upsampled_indices = upsampled_df['index'].values
            
            X_text_balanced.append(X_text[upsampled_indices])
            X_cat_balanced.append(X_cat[upsampled_indices])
            X_other_balanced.append(X_other[upsampled_indices])
            y_balanced.append(y[upsampled_indices])
        else:
            X_text_balanced.append(X_text_class)
            X_cat_balanced.append(X_cat_class)
            X_other_balanced.append(X_other_class)
            y_balanced.append(y_class)
    
    # 合并所有类别的数据
    X_text_final = np.vstack(X_text_balanced)
    X_cat_final = np.vstack(X_cat_balanced)
    X_other_final = np.vstack(X_other_balanced)
    y_final = np.hstack(y_balanced)
    
    # 打乱数据
    shuffle_indices = np.random.permutation(len(y_final))
    X_text_final = X_text_final[shuffle_indices]
    X_cat_final = X_cat_final[shuffle_indices]
    X_other_final = X_other_final[shuffle_indices]
    y_final = y_final[shuffle_indices]
    
    unique_labels_final, counts_final = np.unique(y_final, return_counts=True)
    print(f"重采样后类别分布: {dict(zip(unique_labels_final, counts_final))}")
    
    return X_text_final, X_cat_final, X_other_final, y_final


# --- Multi-Branch MLP 模型定义 ---

class MultiBranchMLP(nn.Module):
    def __init__(self, num_classes, text_embedding_dim=1536, num_categories=NUM_CATEGORIES, cat_embedding_dim=CAT_EMBEDDING_DIM, other_features_dim=5):
        super(MultiBranchMLP, self).__init__()
        
        # 1. Text Branch with LayerNorm and increased capacity
        self.text_norm = nn.LayerNorm(text_embedding_dim)
        self.text_branch = nn.Sequential(
            nn.Linear(text_embedding_dim, 1536),  # 增加容量
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(1536, 768),  # 增加容量
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(768, 512),   # 新增层
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE)
        )

        # 2. Categorical Branch (处理 multi-hot 向量)
        self.cat_branch = nn.Sequential(
            nn.Linear(num_categories, 128),  # 增加容量
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(128, cat_embedding_dim), # cat_embedding_dim 作为输出维度
            nn.ReLU()
        )

        # 3. Other Features Branch (Sentiment + Market)
        self.other_branch = nn.Sequential(
            nn.Linear(other_features_dim, 128),  # 增加容量
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(128, 64),     # 增加容量
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        
        # 4. Classifier Head with more capacity
        combined_dim = 512 + cat_embedding_dim + 32
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 1024),  # 增加容量
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(128, num_classes)
        )

    def forward(self, x_text, x_cat, x_other):
        text_out = self.text_branch(self.text_norm(x_text))
        cat_out = self.cat_branch(x_cat)
        other_out = self.other_branch(x_other)
        
        combined = torch.cat([text_out, cat_out, other_out], dim=1)
        
        return self.classifier(combined)


class FocalLoss(nn.Module):
    """
    Focal Loss 专为处理类别不平衡问题设计。
    它通过降低易于分类样本的权重，使模型更专注于学习难分类的样本。
    """
    def __init__(self, weight=None, gamma=3., alpha=0.25, reduction='mean'):  # 增加gamma值
        super(FocalLoss, self).__init__()
        self.weight = weight
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, input, target):
        # input: (N, C), model output logits
        # target: (N), ground truth labels
        log_pt = nn.functional.log_softmax(input, dim=1)
        pt = torch.exp(log_pt)
        # 获取对应target class的log_pt
        log_pt = log_pt.gather(1, target.view(-1, 1))
        log_pt = log_pt.view(-1)
        # 获取对应target class的pt
        pt = pt.gather(1, target.view(-1, 1))
        pt = pt.view(-1)

        # 计算focal loss
        loss = -1 * self.alpha * (1-pt)**self.gamma * log_pt
        
        # 应用类别权重
        if self.weight is not None:
            # self.weight需要是tensor, 并且在正确的device上
            self.weight = self.weight.to(input.device)
            loss = self.weight[target] * loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


# --- 绘图函数 ---

def plot_confusion_matrix(y_true, y_pred, labels, filepath, title='Confusion Matrix'):
    """
    绘制并保存混淆矩阵图像。
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.savefig(filepath)
    plt.close() # 关闭图像，防止显示
    print(f"混淆矩阵已保存到: {filepath}")

def plot_precision_recall_curve(y_true, y_scores, pos_label_idx, filepath, class_name=None):
    """
    绘制并保存Precision-Recall曲线。
    """
    precision, recall, _ = precision_recall_curve(y_true, y_scores, pos_label=pos_label_idx)
    area = auc(recall, precision)

    title = 'Precision-Recall Curve'
    if class_name:
        title = f'P-R Curve for Class "{class_name}" (AUC = {area:.2f})'
    else:
        title = f'P-R Curve (AUC = {area:.2f})'

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f'P-R Curve (AUC = {area:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(filepath)
    plt.close()
    print(f"P-R曲线图 (类别: {class_name}) 已保存到: {filepath}")


# --- 主执行逻辑 ---

def main():
    print("--- 开始神经网络(MLP)模型训练流程 ---")
    
    # 0. 设置随机种子以确保结果可重复
    set_seed(42)
    print("已设置随机种子为42，确保结果可重复。")
    
    # 1. 设备配置 (自动选择MPS, CUDA或CPU)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("检测到 MPS (Apple Silicon GPU)，将使用其进行训练。")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("检测到 CUDA GPU，将使用其进行训练。")
    else:
        device = torch.device("cpu")
        print("未检测到可用GPU，将使用CPU进行训练。")

    # 2. 加载和准备数据
    try:
        all_data = load_and_prepare_data(DATA_DIR)
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return

    # 3. 按时间划分训练、验证和测试集 (70/10/20)
    train_val_split_point = int(len(all_data) * 0.7)
    val_test_split_point = int(len(all_data) * 0.8)
    
    train_df = all_data.iloc[:train_val_split_point].copy()
    val_df = all_data.iloc[train_val_split_point:val_test_split_point].copy()
    test_df = all_data.iloc[val_test_split_point:].copy()
    
    print(f"数据集划分 -> 训练集: {len(train_df)}, 验证集: {len(val_df)}, 测试集: {len(test_df)}")

    X_train_text, X_train_cat, X_train_other, y_train = create_features_and_labels(train_df)
    X_val_text, X_val_cat, X_val_other, y_val = create_features_and_labels(val_df)
    X_test_text, X_test_cat, X_test_other, y_test = create_features_and_labels(test_df)

    # --- 对训练数据进行重采样平衡 (可选) ---
    if USE_RESAMPLING:
        print("\n--- 应用数据重采样平衡训练集 ---")
        X_train_text, X_train_cat, X_train_other, y_train = balance_dataset_by_resampling(
            X_train_text, X_train_cat, X_train_other, y_train
        )

    # --- 标准化市场特征 (other_features的后4列) ---
    scaler = StandardScaler()
    X_train_other[:, 1:] = scaler.fit_transform(X_train_other[:, 1:])
    X_val_other[:, 1:] = scaler.transform(X_val_other[:, 1:])
    X_test_other[:, 1:] = scaler.transform(X_test_other[:, 1:])
    print("市场特征已标准化。")

    # 4. 标签映射并计算类别权重 (仅使用训练集)
    unique_labels, counts = np.unique(y_train, return_counts=True)
    print(f"训练集中的类别分布: {dict(zip(unique_labels, counts))}")

    label_mapping = {label: i for i, label in enumerate(unique_labels)}
    num_classes = len(unique_labels)
    
    # 动态计算类别权重, n_samples / (n_classes * n_samples_for_class)
    weights_ordered = np.ones(num_classes)
    for i, label in enumerate(unique_labels):
        idx = label_mapping[label]
        count = counts[i]
        weights_ordered[idx] = len(y_train) / (num_classes * count)
    
    class_weights_tensor = torch.FloatTensor(weights_ordered).to(device)
    print(f"动态计算的类别权重 (对应类别索引 0, 1, ...): {weights_ordered}")

    y_train_mapped = np.array([label_mapping[y] for y in y_train])
    y_val_mapped = np.array([label_mapping.get(y) for y in y_val])
    y_test_mapped = np.array([label_mapping.get(y) for y in y_test])


    print(f"动态标签映射: {label_mapping}")

    # 5. 创建PyTorch DataLoader
    train_dataset = TensorDataset(torch.FloatTensor(X_train_text), torch.FloatTensor(X_train_cat), torch.FloatTensor(X_train_other), torch.LongTensor(y_train_mapped))
    val_dataset = TensorDataset(torch.FloatTensor(X_val_text), torch.FloatTensor(X_val_cat), torch.FloatTensor(X_val_other), torch.LongTensor(y_val_mapped))
    test_dataset = TensorDataset(torch.FloatTensor(X_test_text), torch.FloatTensor(X_test_cat), torch.FloatTensor(X_test_other), torch.LongTensor(y_test_mapped))

    train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 6. 初始化模型、损失函数和优化器
    model = MultiBranchMLP(num_classes=num_classes).to(device)
    # criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    criterion = FocalLoss(weight=class_weights_tensor, gamma=3.0, alpha=0.25) # 使用Focal Loss
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    # 使用更温和的学习率调度
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    # --- 早停机制变量 ---
    best_val_f1 = -float('inf') # 改为监控加权F1分数
    epochs_no_improve = 0
    best_model_state = None
    
    print("\n--- 开始训练 (带早停机制，监控加权F1分数) ---")
    for epoch in range(EPOCHS):
        # --- 训练循环 ---
        model.train()
        train_loss = 0
        loop = tqdm(train_loader, leave=False, desc=f"Epoch [{epoch+1}/{EPOCHS}]")
        for x_text, x_cat, x_other, labels in loop:
            x_text, x_cat, x_other, labels = x_text.to(device), x_cat.to(device), x_other.to(device), labels.to(device)
            
            outputs = model(x_text, x_cat, x_other)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())
        
        # --- 验证循环 ---
        model.eval()
        val_loss = 0
        all_val_labels = []
        all_val_preds = []
        with torch.no_grad():
            for x_text, x_cat, x_other, labels in val_loader:
                x_text, x_cat, x_other, labels = x_text.to(device), x_cat.to(device), x_other.to(device), labels.to(device)
                outputs = model(x_text, x_cat, x_other)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                all_val_labels.extend(labels.cpu().numpy())
                all_val_preds.extend(predicted.cpu().numpy())
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        # 计算验证集指标
        val_report = classification_report(all_val_labels, all_val_preds, output_dict=True, zero_division=0)
        val_accuracy = val_report['accuracy']
        val_f1_weighted = val_report['weighted avg']['f1-score']

        print(f"Epoch {epoch+1}/{EPOCHS} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | "
              f"Val Acc: {val_accuracy:.4f} | "
              f"Val F1 (weighted): {val_f1_weighted:.4f}")

        # 更新学习率
        scheduler.step(val_f1_weighted) # 使用ReduceLROnPlateau的step方法
        
        # --- 检查早停条件 (基于加权F1分数) ---
        if val_f1_weighted > best_val_f1:
            best_val_f1 = val_f1_weighted
            epochs_no_improve = 0
            best_model_state = copy.deepcopy(model.state_dict())
            print(f"  (验证集加权 F1 分数 ({val_f1_weighted:.4f}) 提升，保存模型状态)")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"\n验证集加权 F1 分数连续 {PATIENCE} 个epoch没有改善，触发早停。")
                break

    print("\n--- 训练完成 ---")
    
    # 加载在验证集上表现最好的模型
    if best_model_state:
        model.load_state_dict(best_model_state)
        print("已加载在验证集上表现最佳的模型。")
    
    # 7. 在测试集上评估模型
    print("\n--- 在测试集上评估最佳模型 ---")
    model.eval()
    all_test_preds = []
    all_test_probs = []
    with torch.no_grad():
        for x_text, x_cat, x_other, labels in test_loader:
            x_text, x_cat, x_other = x_text.to(device), x_cat.to(device), x_other.to(device)
            outputs = model(x_text, x_cat, x_other)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)
            all_test_probs.extend(probs.cpu().numpy())
            all_test_preds.extend(predicted.cpu().numpy())

    all_test_probs = np.array(all_test_probs)
    
    # 将预测结果映射回原始标签
    reverse_label_mapping = {v: k for k, v in label_mapping.items()}
    y_pred_original = [reverse_label_mapping.get(p, -1) for p in all_test_preds]

    report_labels = sorted(list(set(y_test)))
    
    report = classification_report(
        y_test, 
        y_pred_original, 
        labels=report_labels,
        target_names=[str(l) for l in report_labels],
        digits=4,
        zero_division=0
    )
    print(report)

    # 9. 保存所有产物
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    
    # 保存模型
    model_filename = f'nn_model_sign_{RETURN_TIME}h.pth'
    model_path = os.path.join(MODEL_OUTPUT_DIR, model_filename)
    torch.save(model.state_dict(), model_path)
    print(f"模型已保存到: {model_path}")

    # 保存Scaler
    scaler_filename = f'market_features_scaler_{RETURN_TIME}h.joblib'
    scaler_path = os.path.join(MODEL_OUTPUT_DIR, scaler_filename)
    joblib.dump(scaler, scaler_path)
    print(f"特征缩放器已保存到: {scaler_path}")

    # 保存标签映射
    label_mapping_filename = f'nn_label_mapping_sign_{RETURN_TIME}h.json'
    label_mapping_path = os.path.join(MODEL_OUTPUT_DIR, label_mapping_filename)
    with open(label_mapping_path, 'w') as f:
        # np.int64不可直接json序列化，需要转换
        serializable_mapping = {str(k): int(v) for k, v in label_mapping.items()}
        json.dump(serializable_mapping, f)
    print(f"标签映射已保存到: {label_mapping_path}")
    
    # 绘制并保存混淆矩阵
    cm_filename = f'confusion_matrix_sign_{RETURN_TIME}h.png'
    cm_path = os.path.join(MODEL_OUTPUT_DIR, cm_filename)
    plot_confusion_matrix(y_test, y_pred_original, report_labels, cm_path, title=f'Confusion Matrix')

    # 为每个类别绘制并保存P-R曲线
    for original_label, mapped_idx in label_mapping.items():
        pr_filename = f'pr_curve_class_{original_label}_sign_{RETURN_TIME}h.png'
        pr_path = os.path.join(MODEL_OUTPUT_DIR, pr_filename)
        # y_test_mapped 是 NumPy array, all_test_probs 是 NumPy array
        plot_precision_recall_curve(
            y_test_mapped, 
            all_test_probs[:, mapped_idx], 
            pos_label_idx=mapped_idx, 
            filepath=pr_path,
            class_name=str(original_label)
        )


if __name__ == '__main__':
    main() 