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
LEARNING_RATE = 0.0005
DROPOUT_RATE = 0.6
PATIENCE = 5
WEIGHT_DECAY = 1e-3
# 类别特征embedding维度
CAT_EMBEDDING_DIM = 32
# one-hot类别特征数量
NUM_CATEGORIES = 11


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

    # 6. 标签
    label_col = f'sign_{RETURN_TIME}h'
    y = df[label_col].values
    
    return news_vectors_stack, categories_stack, other_features, y


# --- Multi-Branch MLP 模型定义 ---

class MultiBranchMLP(nn.Module):
    def __init__(self, num_classes, text_embedding_dim=1536, num_categories=NUM_CATEGORIES, cat_embedding_dim=CAT_EMBEDDING_DIM, other_features_dim=5):
        super(MultiBranchMLP, self).__init__()
        
        # 1. Text Branch with LayerNorm and increased capacity
        self.text_norm = nn.LayerNorm(text_embedding_dim)
        self.text_branch = nn.Sequential(
            nn.Linear(text_embedding_dim, 1024),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE)
        )

        # 2. Categorical Branch (处理 multi-hot 向量)
        self.cat_branch = nn.Sequential(
            nn.Linear(num_categories, 64),
            nn.ReLU(),
            nn.Linear(64, cat_embedding_dim), # cat_embedding_dim 作为输出维度
            nn.ReLU()
        )

        # 3. Other Features Branch (Sentiment + Market)
        self.other_branch = nn.Sequential(
            nn.Linear(other_features_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        
        # 4. Classifier Head
        combined_dim = 512 + cat_embedding_dim + 32
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 512),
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
    def __init__(self, weight=None, gamma=2., reduction='mean'):
        super(FocalLoss, self).__init__()
        self.weight = weight
        self.gamma = gamma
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
        loss = -1 * (1-pt)**self.gamma * log_pt
        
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

def plot_precision_recall_curve(y_true, y_scores, pos_label_idx, filepath):
    """
    绘制并保存Precision-Recall曲线。
    """
    precision, recall, _ = precision_recall_curve(y_true, y_scores, pos_label=pos_label_idx)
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
    
    # 手动设置类别权重，以提升类别'1'的召回率
    weights = {
        1: 2.0,
        -1: 0.8
    }
    weights_ordered = np.ones(num_classes)
    for label, weight in weights.items():
        if label in label_mapping:
            weights_ordered[label_mapping[label]] = weight
    
    class_weights_tensor = torch.FloatTensor(weights_ordered).to(device)
    print(f"手动设置的类别权重 (对应标签 {list(label_mapping.keys())}): {weights_ordered}")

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
    criterion = FocalLoss(weight=class_weights_tensor, gamma=2.0) # 使用Focal Loss
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    
    # --- 早停机制变量 ---
    best_val_f1 = -float('inf') # 改为监控F1分数
    epochs_no_improve = 0
    best_model_state = None
    
    print("\n--- 开始训练 (带早停机制，监控F1分数) ---")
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
        # 假设'1'是正类标签对应的mapped label
        pos_label_str = str(label_mapping.get(1, 1))
        val_precision = val_report.get(pos_label_str, {}).get('precision', 0)
        val_recall = val_report.get(pos_label_str, {}).get('recall', 0)
        val_f1 = val_report.get(pos_label_str, {}).get('f1-score', 0)

        print(f"Epoch {epoch+1}/{EPOCHS} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | "
              f"Val Acc: {val_accuracy:.2f} | "
              f"Val P(+1): {val_precision:.4f} | "
              f"Val R(+1): {val_recall:.4f} | "
              f"Val F1(+1): {val_f1:.4f}")

        # 更新学习率
        scheduler.step()
        
        # --- 检查早停条件 (基于F1分数) ---
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_no_improve = 0
            best_model_state = copy.deepcopy(model.state_dict())
            print(f"  (验证集 F1 分数 ({val_f1:.4f}) 提升，保存模型状态)")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"\n验证集 F1 分数连续 {PATIENCE} 个epoch没有改善，触发早停。")
                break

    print("\n--- 训练完成 ---")
    
    # 加载在验证集上表现最好的模型
    if best_model_state:
        model.load_state_dict(best_model_state)
        print("已加载在验证集上表现最佳的模型。")
    
    # 7. 在测试集上使用动态阈值评估模型
    print("\n--- 在测试集上评估最佳模型 (使用动态百分位阈值) ---")
    model.eval()
    test_probs = []
    with torch.no_grad():
        for x_text, x_cat, x_other, _ in test_loader:
            x_text, x_cat, x_other = x_text.to(device), x_cat.to(device), x_other.to(device)
            outputs = model(x_text, x_cat, x_other)
            probs = torch.softmax(outputs, dim=1)[:, label_mapping[1]]
            test_probs.extend(probs.cpu().numpy())

    test_probs = np.array(test_probs)

    # 动态计算阈值，使得正类预测比例约为20%
    # 这是通过取概率的80th percentile来实现的
    TARGET_POSITIVE_RATIO = 0.2
    best_threshold = np.percentile(test_probs, 100 * (1 - TARGET_POSITIVE_RATIO))

    #print(f"动态计算阈值为 {best_threshold:.4f} 以达到约 {TARGET_POSITIVE_RATIO:.0%} 的正类预测比例。")

    y_pred_tuned = (test_probs >= best_threshold).astype(int)
    
    # 将预测结果映射回原始标签
    reverse_label_mapping = {v: k for k, v in label_mapping.items()}
    y_pred_original = [reverse_label_mapping.get(p, -1) for p in y_pred_tuned]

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
    
    # 保存评估报告
    report_filename = f'classification_report_sign_{RETURN_TIME}h.txt'
    report_path = os.path.join(MODEL_OUTPUT_DIR, report_filename)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"--- 神经网络模型评估报告 ---\n")
        f.write(f"模型训练时间: {time_str}\n")
        f.write(f"预测时间段: {RETURN_TIME}小时\n")
        f.write(f"动态阈值: {best_threshold:.4f}\n")
        f.write(f"目标正类预测比例: {TARGET_POSITIVE_RATIO:.0%}\n")
        f.write(f"类别权重设置: {weights}\n")
        f.write(f"测试集大小: {len(y_test)} 样本\n")
        f.write(f"测试集真实分布: {dict(zip(*np.unique(y_test, return_counts=True)))}\n")
        f.write(f"预测分布: {dict(zip(*np.unique(y_pred_original, return_counts=True)))}\n")
        f.write("\n--- 分类报告 ---\n")
        f.write(report)
    print(f"评估报告已保存到: {report_path}")
    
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
    
    # 保存最佳阈值
    threshold_path = os.path.join(MODEL_OUTPUT_DIR, 'best_threshold.json')
    with open(threshold_path, 'w') as f:
        json.dump({'best_threshold': float(best_threshold), 'comment': f'Dynamic percentile threshold for {TARGET_POSITIVE_RATIO:.0%} positive ratio'}, f)
    print(f"最佳阈值已保存到: {threshold_path}")

    # 绘制并保存混淆矩阵
    cm_filename = f'confusion_matrix_tuned_sign_{RETURN_TIME}h.png'
    cm_path = os.path.join(MODEL_OUTPUT_DIR, cm_filename)
    plot_confusion_matrix(y_test, y_pred_original, report_labels, cm_path, title=f'Confusion Matrix (Threshold={best_threshold:.4f})')

    # 绘制并保存P-R曲线
    pr_filename = f'pr_curve_sign_{RETURN_TIME}h.png'
    pr_path = os.path.join(MODEL_OUTPUT_DIR, pr_filename)
    plot_precision_recall_curve(y_test_mapped, test_probs, label_mapping[1], pr_path)


if __name__ == '__main__':
    main() 