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

# ---------- DNN模型（比SimpleMLP稍深）----------
class DeepNN(nn.Module):
    def __init__(self, input_size, hidden_sizes, num_classes, dropout_rate=0.3):
        super(DeepNN, self).__init__()
        layers = []
        prev = input_size
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if x.dim() == 3:
            x = x.view(x.size(0), -1)
        return self.net(x)

# ---------- 工具函数（与之前相同）----------
def train_one_epoch(model, optimizer, loader, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for data, labels in loader:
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
    return total_loss / len(loader), 100 * correct / total

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_true, all_pred = [], []
    with torch.no_grad():
        for data, labels in loader:
            data, labels = data.to(device), labels.to(device)
            outputs = model(data)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, pred = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (pred == labels).sum().item()
            all_true.extend(labels.cpu().numpy())
            all_pred.extend(pred.cpu().numpy())
    return total_loss / len(loader), 100 * correct / total, all_true, all_pred

class MyDataSet(torch.utils.data.Dataset):
    def __init__(self, data, labels):
        self.data = torch.FloatTensor(data)
        self.labels = torch.LongTensor(labels)
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# ---------- 训练主函数 ----------
if __name__ == "__main__":
    # 数据路径（假设已筛选好30个特征）
    data_path = 'methydeep_data_30features.pkl'
    data = pd.read_pickle(data_path).replace(np.nan, 0)
    print("数据形状:", data.shape)

    # 假设数据中最后一列为标签，其余30列为特征
    feature_cols = data.columns[:-1]   # 30个特征列名
    X = data[feature_cols].values
    y = data.iloc[:, -1].values

    # 标签编码
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    print("类别数:", len(le.classes_))
    np.save('le_classes.npy', le.classes_)  

    # 类别权重
    class_weights = compute_class_weight('balanced', classes=np.unique(y_encoded), y=y_encoded)

    # 模型参数
    INPUT_SIZE = X.shape[1]   # 应为30
    HIDDEN_SIZES = [230, 192, 154, 116, 78, 40]   # 参考论文中的DNN结构
    BATCH_SIZE = 64
    EPOCHS = 30
    LR = 0.0005
    LRF = 0.001
    N_SPLITS = 10

    print(f"输入特征数: {INPUT_SIZE} (应为30)")
    print(f"隐藏层: {HIDDEN_SIZES}")

    kfold = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    results = {'acc': [], 'f1': [], 'recall': [], 'precision': []}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X, y_encoded)):
        print(f"\n========== Fold {fold} ==========")
        X_train, y_train = X[train_idx], y_encoded[train_idx]
        X_val, y_val = X[val_idx], y_encoded[val_idx]

        X_train = X_train.reshape(-1, 1, INPUT_SIZE)
        X_val = X_val.reshape(-1, 1, INPUT_SIZE)

        train_loader = torch.utils.data.DataLoader(
            MyDataSet(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
        val_loader = torch.utils.data.DataLoader(
            MyDataSet(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)

        model = DeepNN(INPUT_SIZE, HIDDEN_SIZES, len(le.classes_)).to(device)
        optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
        lf = lambda x: ((1 + math.cos(x * math.pi / EPOCHS)) / 2) * (1 - LRF) + LRF
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
        criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor(class_weights).to(device))

        best_val_loss = float('inf')
        best_metrics = {}

        for epoch in range(EPOCHS):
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
                torch.save(model.state_dict(), f"Methy_Model/methydeep_fold{fold}.pth")

            if (epoch+1) % 5 == 0:
                print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.2f}%")

        print(f"Fold {fold} best: Acc={best_metrics['acc']:.2f}%, F1={best_metrics['f1']:.4f}")
        for k in results:
            results[k].append(best_metrics[k])

    print("\n========== 10-fold CV 最终结果 ==========")
    for k in results:
        print(f"{k}: {np.mean(results[k]):.4f} ± {np.std(results[k]):.4f}")