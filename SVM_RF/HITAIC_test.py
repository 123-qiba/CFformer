import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, recall_score, precision_score, classification_report
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# ---------- 模型定义（必须与训练时完全一致）----------
class SimpleMLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, num_classes, dropout_rate=0.3):
        super().__init__()
        layers = []
        prev = input_size
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        if x.dim() == 3:
            x = x.view(x.size(0), -1)
        return self.network(x)

# ---------- Top-k 准确率（自动处理 k 越界）----------
def top_k_accuracy(outputs, labels, k=4):
    with torch.no_grad():
        n_classes = outputs.size(1)
        k = min(k, n_classes)
        if k == 0:
            return 0.0
        _, topk = outputs.topk(k, dim=1)
        labels = labels.view(-1, 1).expand_as(topk)
        correct = (topk == labels).any(dim=1).float().sum().item()
    return correct / len(labels)

# ---------- 层次预测函数 ----------
def predict_hitaic(model_layer1, model_layer2_dict, le_layer1, le2_dict, X):
    model_layer1.eval()
    X_tensor = torch.FloatTensor(X).to(device)
    if X_tensor.dim() == 2:
        X_tensor = X_tensor.unsqueeze(1)

    with torch.no_grad():
        logits1 = model_layer1(X_tensor)
        probs1 = torch.softmax(logits1, dim=1)
        pred1_idx = torch.argmax(probs1, dim=1).cpu().numpy()
    pred1_labels = le_layer1.inverse_transform(pred1_idx)

    pred2_labels = []
    for i, first_label in enumerate(pred1_labels):
        if first_label in model_layer2_dict:
            model2 = model_layer2_dict[first_label]
            le2 = le2_dict[first_label]
            model2.eval()
            with torch.no_grad():
                out2 = model2(X_tensor[i].unsqueeze(0))
                pred2_idx = torch.argmax(out2, dim=1).item()
                pred2 = le2.inverse_transform([pred2_idx])[0]
        else:
            pred2 = 'Unknown'
        pred2_labels.append(pred2)

    return pred1_labels, pred2_labels, logits1

if __name__ == "__main__":
    # ========== 配置路径 ==========
    test_path = '../tol_data/test.pkl' # 测试数据路径
    # test_path = '../tol_data/TCGA.pkl'  # 如果需要测试 TCGA 数据，请修改为对应路径
    # test_path = '../tol_data/rna.pkl'  # 如果需要
    model_dir = './'   # 模型和编码器存放目录

    # ========== 1. 加载测试数据 ==========
    data_test = pd.read_pickle(test_path).replace(np.nan, 0)
    X_test = data_test.iloc[:, :-1].values
    cancer_types_true = data_test.iloc[:, -1].values   # 真实癌症类型

    print(f"测试数据形状: {X_test.shape}")
    print(f"测试样本数: {len(cancer_types_true)}")

    # ========== 2. 加载模型和编码器 ==========
    INPUT_SIZE = X_test.shape[1]
    HIDDEN_SIZES = [512, 256, 128]   # 与训练时一致

    # 加载第一层标签编码器
    le_layer1 = LabelEncoder()
    le_layer1.classes_ = np.load(f'{model_dir}le_layer1.npy', allow_pickle=True)

    # 加载第一层模型（假设使用 fold0 的权重）
    model_layer1 = SimpleMLP(INPUT_SIZE, HIDDEN_SIZES, len(le_layer1.classes_)).to(device)
    model_layer1.load_state_dict(torch.load(f'HITAIC_Model/{model_dir}hitaic_Layer1_fold0.pth', map_location=device))
    model_layer1.eval()
    print(f"已加载第一层模型，类别数: {len(le_layer1.classes_)}")

    # 加载第二层模型和编码器
    layer1_classes = le_layer1.classes_
    model_layer2_dict = {}
    le2_dict = {}
    for cls in layer1_classes:
        try:
            le2 = LabelEncoder()
            le2.classes_ = np.load(f'{model_dir}le2_{cls}.npy', allow_pickle=True)
            model2 = SimpleMLP(INPUT_SIZE, HIDDEN_SIZES, len(le2.classes_)).to(device)
            model2.load_state_dict(torch.load(f'HITAIC_Model/{model_dir}hitaic_Layer2_{cls}_fold0.pth', map_location=device))
            model_layer2_dict[cls] = model2
            le2_dict[cls] = le2
            print(f"已加载第二层模型: {cls}")
        except FileNotFoundError:
            print(f"警告: 未找到第二层模型 {cls}，该大类将无法进行第二层预测")

    # ========== 3. 定义第一层映射（必须与训练时一致）==========
    layer1_mapping = {
        'BLCA': 'Other_Carcinoma',
        'BRCA': 'Adenocarcinoma',
        'COAD': 'Adenocarcinoma',
        'CRC': 'Adenocarcinoma',
        'EAC': 'Adenocarcinoma',
        'GC': 'Adenocarcinoma',
        'HCC': 'Adenocarcinoma',
        'LC': 'Other_Carcinoma',
        'MB': 'Other_Tumor',
        'NF': 'Other_Tumor',
        'PCa': 'Adenocarcinoma',
        'PDAC': 'Adenocarcinoma',
        'health': 'Normal'
        # 如有其他类型，请补充
    }

    # ========== 4. 执行预测 ==========
    pred1, pred2, logits1 = predict_hitaic(
        model_layer1, model_layer2_dict, le_layer1, le2_dict, X_test
    )

    # 生成第一层真实标签
    true_layer1 = np.array([layer1_mapping.get(ct, 'Other') for ct in cancer_types_true])

    # ========== 5. 第一层结果计算 ==========
    # 注意：如果训练时包含 'Other' 类，则不应过滤；否则需根据实际需求决定是否过滤。
    # 此处假设训练时包含 'Other' 类，因此不过滤任何样本。
    # 若需要过滤，请取消下面注释，并调整后续代码。
    # valid_mask = true_layer1 != 'Other'
    # print(f"警告: {np.sum(~valid_mask)} 个测试样本的第一层标签为 'Other'，将被忽略")
    valid_mask = np.ones(len(true_layer1), dtype=bool)   # 保留所有样本

    true_layer1_filt = true_layer1[valid_mask]
    pred1_filt = np.array(pred1)[valid_mask]
    logits1_filt = logits1[valid_mask]

    # 第一层整体指标
    acc1 = np.mean(true_layer1_filt == pred1_filt)
    f1_1 = f1_score(true_layer1_filt, pred1_filt, average='weighted')
    recall_1 = recall_score(true_layer1_filt, pred1_filt, average='weighted')
    precision_1 = precision_score(true_layer1_filt, pred1_filt, average='weighted', zero_division=0)

    # 第一层 Top-4 准确率（需要将真实标签转换为整数索引）
    # 注意：le_layer1 可能不包含 'Other'，如果 true_layer1_filt 中包含 'Other' 且 le_layer1 中没有，需要处理。
    # 此处假设 true_layer1_filt 中所有类别都在 le_layer1.classes_ 中。
    true_layer1_idx = le_layer1.transform(true_layer1_filt)
    top4_acc1 = top_k_accuracy(logits1_filt, torch.LongTensor(true_layer1_idx).to(device), k=4)

    print("\n========== HiTAIC 测试结果（第一层） ==========")
    print(f"有效样本数: {len(true_layer1_filt)} / {len(true_layer1)}")
    print(f"准确率: {acc1:.4f}")
    print(f"F1 (加权): {f1_1:.4f}")
    print(f"召回率 (加权): {recall_1:.4f}")
    print(f"精确率 (加权): {precision_1:.4f}")
    print(f"Top-4 准确率: {top4_acc1:.4f}")

    print("\n第一层各类别详细性能:")
    print(classification_report(true_layer1_filt, pred1_filt, target_names=le_layer1.classes_, zero_division=0))

    # ========== 6. 第二层结果计算 ==========
    # 第二层有效样本：第一层预测正确 且 第二层预测不为 'Unknown'
    cancer_types_true_filt = cancer_types_true[valid_mask]
    pred2_filt = np.array(pred2)[valid_mask]

    valid2_mask = (true_layer1_filt == pred1_filt) & (pred2_filt != 'Unknown')
    true2 = cancer_types_true_filt[valid2_mask]
    pred2_valid = pred2_filt[valid2_mask]

    if len(true2) > 0:
        acc2 = np.mean(true2 == pred2_valid)
        f1_2 = f1_score(true2, pred2_valid, average='weighted')
        recall_2 = recall_score(true2, pred2_valid, average='weighted')
        precision_2 = precision_score(true2, pred2_valid, average='weighted', zero_division=0)

        print("\n========== HiTAIC 测试结果（第二层） ==========")
        print(f"有效样本数: {len(true2)} / {len(true_layer1_filt)}")
        print(f"准确率: {acc2:.4f}")
        print(f"F1 (加权): {f1_2:.4f}")
        print(f"召回率 (加权): {recall_2:.4f}")
        print(f"精确率 (加权): {precision_2:.4f}")

        print("\n第二层各类别详细性能:")
        # 获取所有在训练集中出现的癌症类型（假设有全局编码器文件）
        try:
            le_layer2 = LabelEncoder()
            le_layer2.classes_ = np.load(f'{model_dir}le_layer2.npy', allow_pickle=True)
            target_names = le_layer2.classes_
        except FileNotFoundError:
            # 如果没有全局编码器，则使用当前出现的类别
            target_names = sorted(set(true2) | set(pred2_valid))
        print(classification_report(true2, pred2_valid, labels=target_names, target_names=target_names, zero_division=0))
    else:
        print("\n第二层无有效样本，无法计算指标。")
    # ========== 7. 总体端到端性能（最终细类预测，包含所有测试样本） ==========
    print("\n" + "="*50)
    print("总体测试结果（基于第二层细类预测）")
    print("="*50)

    # 最终预测标签（第二层预测结果，若第二层为 'Unknown' 则保留）
    final_pred = np.array(pred2)
    true_final = cancer_types_true

    # 1. 输出分类报告表格（自动包含每个类别的 precision, recall, f1-score）
    print("\n每个类别的详细指标：")
    all_labels = sorted(set(true_final) | set(final_pred))
    report = classification_report(
        true_final, final_pred,
        labels=all_labels,
        target_names=all_labels,
        zero_division=0,
        output_dict=False,
        digits=4      # 先直接打印表格
    )
    print(report)

    # 2. 单独提取加权平均指标（也可从 report 字典中获取，此处用函数计算更直接）
    overall_precision = precision_score(true_final, final_pred, average='weighted', zero_division=0)
    overall_recall = recall_score(true_final, final_pred, average='weighted', zero_division=0)
    overall_f1 = f1_score(true_final, final_pred, average='weighted', zero_division=0)
    overall_acc = np.mean(true_final == final_pred)

    print("\n总体加权平均指标：")
    print(f"总体准确率 (Accuracy):        {overall_acc:.4f}")
    print(f"总体加权精确率 (Precision):   {overall_precision:.4f}")
    print(f"总体加权召回率 (Recall):      {overall_recall:.4f}")
    print(f"总体加权 F1 分数 (F1-score):  {overall_f1:.4f}")

    # 3. （可选）若需查看每个类别的准确率（即召回率），可从字典中提取
    report_dict = classification_report(
        true_final, final_pred,
        labels=all_labels,
        target_names=all_labels,
        zero_division=0,
        output_dict=True,
        digits=4
    )
    print("\n每个类别的准确率（此处即为召回率/灵敏度）：")
    for label in all_labels:
        if label in report_dict and isinstance(report_dict[label], dict):
            recall = report_dict[label].get('recall', 0.0)
            print(f"  {label}: {recall:.4f}")
    # 4. 计算并打印每个类别的真实准确率（One-vs-Rest 视角）
    print("\n每个类别的准确率（One-vs-Rest 定义，非召回率）：")
    n_samples = len(true_final)
    for label in all_labels:
        # 将当前类别视为正类，其他所有类别视为负类
        tp = np.sum((true_final == label) & (final_pred == label))
        tn = np.sum((true_final != label) & (final_pred != label))
        fp = np.sum((true_final != label) & (final_pred == label))
        fn = np.sum((true_final == label) & (final_pred != label))
        
        accuracy_label = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
        print(f"  {label}: {accuracy_label:.4f}  (TP={tp}, TN={tn}, FP={fp}, FN={fn})")