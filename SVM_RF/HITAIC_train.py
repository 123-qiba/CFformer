import pandas as pd
import numpy as np
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, recall_score, precision_score
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# ---------- MLP模型定义（与之前相同）----------
class SimpleMLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, num_classes, dropout_rate=0.3):
        super(SimpleMLP, self).__init__()
        layers = []
        prev_size = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        if x.dim() == 3:
            x = x.view(x.size(0), -1)
        return self.network(x)

# ---------- 工具函数 ----------
def train_one_epoch(model, optimizer, data_loader, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for data, labels in data_loader:
        data, labels = data.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        _, pred = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (pred == labels).sum().item()
    return total_loss / len(data_loader), 100 * correct / total

def evaluate(model, data_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_true, all_pred = [], []
    with torch.no_grad():
        for data, labels in data_loader:
            data, labels = data.to(device), labels.to(device)
            outputs = model(data)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, pred = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (pred == labels).sum().item()
            all_true.extend(labels.cpu().numpy())
            all_pred.extend(pred.cpu().numpy())
    return total_loss / len(data_loader), 100 * correct / total, all_true, all_pred

class MyDataSet(torch.utils.data.Dataset):
    def __init__(self, data, labels):
        self.data = torch.FloatTensor(data)
        self.labels = torch.LongTensor(labels)
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def train_single_layer(X, y, layer_name, input_size, hidden_sizes, num_classes,
                       batch_size, epochs, lr, lrf, class_weights, n_splits=10):
    """训练单个层次的MLP分类器"""
    print(f"\n========== 训练 {layer_name} 层 ==========")
    kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    results = {'acc': [], 'f1': [], 'recall': [], 'precision': []}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X, y)):
        print(f"\n----- Fold {fold} -----")
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        # reshape to (n_samples, 1, n_features)
        X_train = X_train.reshape(-1, 1, input_size)
        X_val = X_val.reshape(-1, 1, input_size)

        train_loader = torch.utils.data.DataLoader(
            MyDataSet(X_train, y_train), batch_size=batch_size, shuffle=True)
        val_loader = torch.utils.data.DataLoader(
            MyDataSet(X_val, y_val), batch_size=batch_size, shuffle=False)

        model = SimpleMLP(input_size, hidden_sizes, num_classes).to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        lf = lambda x: ((1 + math.cos(x * math.pi / epochs)) / 2) * (1 - lrf) + lrf
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
        criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor(class_weights).to(device))

        best_val_loss = float('inf')
        best_metrics = {}

        for epoch in range(epochs):
            train_loss, train_acc = train_one_epoch(model, optimizer, train_loader, criterion, device)
            scheduler.step()
            val_loss, val_acc, true, pred = evaluate(model, val_loader, criterion, device)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_metrics = {
                    'acc': val_acc,
                    'f1': f1_score(true, pred, average='weighted'),
                    'recall': recall_score(true, pred, average='weighted'),
                    'precision': precision_score(true, pred, average='weighted', zero_division=0)
                }
                # 保存模型权重（可选）
                torch.save(model.state_dict(), f"HITAIC_Model/hitaic_{layer_name}_fold{fold}.pth")

            if (epoch+1) % 5 == 0:
                print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.2f}%")

        print(f"Fold {fold} best: Acc={best_metrics['acc']:.2f}%, F1={best_metrics['f1']:.4f}")
        for k in results:
            results[k].append(best_metrics[k])

    # 汇总
    print(f"\n{layer_name} 层 {n_splits}-fold CV 结果:")
    for k in results:
        mean_val = np.mean(results[k])
        std_val = np.std(results[k])
        print(f"  {k}: {mean_val:.4f} ± {std_val:.4f}")
    return results

if __name__ == "__main__":
    # ---------- 1. 加载数据（假设最后一列为癌症类型标签，其余为特征）----------
    data_path = 'tol_data/train.pkl'  
    data = pd.read_pickle(data_path).replace(np.nan, 0)
    print("数据形状:", data.shape)

    # 假设最后一列是癌症类型标签（如 'LUAD', 'LUSC', 'BRCA' 等）
    X = data.iloc[:, :-1].values
    cancer_types = data.iloc[:, -1].values

    # ---------- 2. 定义第一层映射（根据癌症类型映射到其所属的大类）----------
    # 用户需根据实际数据中的癌症类型名称，手动定义此字典
    # 示例（请根据您的数据修改）：
    layer1_mapping = {
        'BLCA': 'Other_Carcinoma', 
        'BRCA': 'Adenocarcinoma',
        'COAD': 'Adenocarcinoma',
        'CRC': 'Adenocarcinoma',
        'EAC': 'Adenocarcinoma',
        'GC': 'Adenocarcinoma',
        'HCC': 'Other_Carcinoma', 
        'LC': 'Other_Carcinoma',  
        'MB': 'Other_Tumor',      
        'NF': 'Other_Tumor',       
        'PCa': 'Adenocarcinoma',
        'PDAC': 'Adenocarcinoma',
        'health': 'Normal',         
    }

    # 生成第一层标签
    layer1_labels = np.array([layer1_mapping.get(ct, 'Other') for ct in cancer_types])
    # 检查是否有未映射的类型
    if 'Other' in layer1_labels:
        print("警告：以下癌症类型未在映射中定义，将被归为 'Other' 类：")
        unique_other = set(cancer_types[layer1_labels == 'Other'])
        print(unique_other)
        # 可选择终止或继续
        # raise ValueError("请完善 layer1_mapping 映射")

    # ---------- 3. 编码第一层和第二层标签 ----------
    # 第一层编码
    le_layer1 = LabelEncoder()
    y_layer1 = le_layer1.fit_transform(layer1_labels)
    print("第一层类别:", le_layer1.classes_)

    # 第二层编码（原始癌症类型）
    le_layer2 = LabelEncoder()
    y_layer2 = le_layer2.fit_transform(cancer_types)
    print("第二层类别数:", len(le_layer2.classes_))

    # ---------- 4. 计算类别权重（可选）----------
    class_weights_layer1 = compute_class_weight('balanced', classes=np.unique(y_layer1), y=y_layer1)
    class_weights_layer2 = compute_class_weight('balanced', classes=np.unique(y_layer2), y=y_layer2)

    # ---------- 5. 模型公共参数 ----------
    INPUT_SIZE = X.shape[1]
    HIDDEN_SIZES = [512, 256, 128]
    BATCH_SIZE = 64
    EPOCHS = 20
    LR = 0.0001
    LRF = 0.001

    # ---------- 6. 训练第一层分类器 ----------
    num_classes_layer1 = len(le_layer1.classes_)
    train_single_layer(X, y_layer1, "Layer1", INPUT_SIZE, HIDDEN_SIZES, num_classes_layer1,
                       BATCH_SIZE, EPOCHS, LR, LRF, class_weights_layer1)

    # ---------- 7. 为每个第一层类别训练第二层分类器 ----------
    # 对每个大类，筛选出属于该大类的样本，训练区分具体癌症类型的分类器
    layer1_unique = le_layer1.classes_
    for layer1_class in layer1_unique:
        print(f"\n========== 为第一层类别 '{layer1_class}' 训练第二层分类器 ==========")
        # 获取属于该类别的样本索引
        mask = (layer1_labels == layer1_class)
        if np.sum(mask) < 10:
            print(f"  样本数过少 ({np.sum(mask)})，跳过该大类")
            continue

        X_sub = X[mask]
        y_sub = cancer_types[mask]   # 原始癌症类型标签

        # 重新编码第二层标签（子集可能缺少某些癌症类型）
        le_sub = LabelEncoder()
        y_sub_encoded = le_sub.fit_transform(y_sub)
        print(f"  该大类包含的癌症类型: {le_sub.classes_}")

        # 计算子集类别权重
        class_weights_sub = compute_class_weight('balanced', classes=np.unique(y_sub_encoded), y=y_sub_encoded)

        num_classes_sub = len(le_sub.classes_)
        # 训练该大类的第二层分类器
        train_single_layer(X_sub, y_sub_encoded, f"Layer2_{layer1_class}", INPUT_SIZE, HIDDEN_SIZES,
                           num_classes_sub, BATCH_SIZE, EPOCHS, LR, LRF, class_weights_sub)

        # 保存该大类的标签编码器，供测试时使用
        # 可以使用 pickle 保存 le_sub，或保存 classes_ 数组
        np.save(f"le2_{layer1_class}.npy", le_sub.classes_)

    # 保存第一层编码器
    np.save('le_layer1.npy', le_layer1.classes_)
    np.save('le_layer2.npy', le_layer2.classes_)  # 全局第二层编码器（可能不需要）