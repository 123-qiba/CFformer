import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, recall_score, precision_score, classification_report
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------- DNN模型（需与训练一致）----------
class DeepNN(nn.Module):
    def __init__(self, input_size, hidden_sizes, num_classes):
        super().__init__()
        layers = []
        prev = input_size
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if x.dim() == 3:
            x = x.view(x.size(0), -1)
        return self.net(x)

def top_k_accuracy(outputs, labels, k=4):
    with torch.no_grad():
        _, topk = outputs.topk(k, dim=1)
        labels = labels.view(-1, 1).expand_as(topk)
        correct = (topk == labels).any(dim=1).float().sum().item()
    return correct / len(labels)

# ---------- 新增：详细结果打印函数（仿 BELIVE 风格）----------
def print_comprehensive_results(y_true, y_pred_top1, y_prob, class_names, topk=4):
    """
    y_true: 真实标签编码 (n_samples,)
    y_pred_top1: Top-1 预测编码 (n_samples,)
    y_prob: 预测概率矩阵 (n_samples, n_classes)
    class_names: 类别名称列表
    topk: Top-k 中的 k
    """
    num_classes = len(class_names)
    
    # 辅助函数：计算 One-vs-Rest 准确率
    def compute_per_class_accuracy(y_true, pred_correct_mask):
        acc_list = []
        for c in range(num_classes):
            tp = np.sum((y_true == c) & pred_correct_mask)
            tn = np.sum((y_true != c) & ~pred_correct_mask)
            fp = np.sum((y_true != c) & pred_correct_mask)
            fn = np.sum((y_true == c) & ~pred_correct_mask)
            total = tp + tn + fp + fn
            acc = (tp + tn) / total if total > 0 else 0.0
            acc_list.append(acc)
        return np.array(acc_list)
    
    # 辅助函数：计算每个类别的 TN
    def compute_per_class_tn(y_true, pred_correct_mask):
        tn_list = []
        for c in range(num_classes):
            tn = np.sum((y_true != c) & ~pred_correct_mask)
            tn_list.append(tn)
        return np.array(tn_list)
    
    # 测试集中实际出现的类别（避免全零行）
    present_labels = np.unique(y_true)
    present_class_names = [class_names[l] for l in present_labels]
    
    # ====================== Top-1 评估 ======================
    correct_top1 = (y_pred_top1 == y_true)
    acc_top1 = compute_per_class_accuracy(y_true, correct_top1)
    tn_top1 = compute_per_class_tn(y_true, correct_top1)
    
    # 使用 classification_report 获取每类精确率/召回率/F1
    report_dict = classification_report(
        y_true, y_pred_top1,
        labels=present_labels,
        target_names=present_class_names,
        output_dict=True,
        zero_division=0,
        digits=4
    )
    
    prec_top1 = np.zeros(num_classes)
    rec_top1 = np.zeros(num_classes)
    f1_top1 = np.zeros(num_classes)
    support_top1 = np.zeros(num_classes, dtype=int)
    class_counts = np.bincount(y_true, minlength=num_classes)
    for i, label in enumerate(present_labels):
        name = class_names[label]
        prec_top1[label] = report_dict[name]['precision']
        rec_top1[label] = report_dict[name]['recall']
        f1_top1[label] = report_dict[name]['f1-score']
        support_top1[label] = class_counts[label]
    
    df_top1 = pd.DataFrame({
        'Accuracy': acc_top1[present_labels],
        'Precision': prec_top1[present_labels],
        'Recall': rec_top1[present_labels],
        'F1-score': f1_top1[present_labels],
        'TN': tn_top1[present_labels],
        'Support': support_top1[present_labels]
    }, index=present_class_names)
    
    # 加权平均行
    weighted_acc_top1 = np.average(acc_top1[present_labels], weights=support_top1[present_labels])
    weighted_prec_top1 = np.average(prec_top1[present_labels], weights=support_top1[present_labels])
    weighted_rec_top1 = np.average(rec_top1[present_labels], weights=support_top1[present_labels])
    weighted_f1_top1 = np.average(f1_top1[present_labels], weights=support_top1[present_labels])
    df_top1.loc['weighted avg'] = [
        weighted_acc_top1, weighted_prec_top1, weighted_rec_top1, weighted_f1_top1,
        np.sum(tn_top1[present_labels]),
        np.sum(support_top1[present_labels])
    ]
    
    # ====================== Top-4 评估 ======================
    # 获取 Top-k 预测索引
    topk_pred = np.argsort(y_prob, axis=1)[:, -topk:]
    correct_topk = np.array([y_true[i] in topk_pred[i] for i in range(len(y_true))])
    
    acc_top4 = compute_per_class_accuracy(y_true, correct_topk)
    tn_top4 = compute_per_class_tn(y_true, correct_topk)
    
    # 基于 Top-k 统计的精确率/召回率/F1（参考 BELIVE 的 evaluate_predictions 逻辑）
    tp = np.zeros(num_classes)
    fp = np.zeros(num_classes)
    fn = np.zeros(num_classes)
    for i in range(len(y_true)):
        true_c = y_true[i]
        if true_c not in topk_pred[i]:
            fn[true_c] += 1
        for pred_c in topk_pred[i]:
            if pred_c == true_c:
                tp[pred_c] += 1
            else:
                fp[pred_c] += 1
    
    prec_top4 = np.zeros(num_classes)
    rec_top4 = np.zeros(num_classes)
    f1_top4 = np.zeros(num_classes)
    for c in range(num_classes):
        if tp[c] + fp[c] > 0:
            prec_top4[c] = tp[c] / (tp[c] + fp[c])
        if tp[c] + fn[c] > 0:
            rec_top4[c] = tp[c] / (tp[c] + fn[c])
        if prec_top4[c] + rec_top4[c] > 0:
            f1_top4[c] = 2 * prec_top4[c] * rec_top4[c] / (prec_top4[c] + rec_top4[c])
    
    support_top4 = class_counts  # 与 Top-1 相同
    
    df_top4 = pd.DataFrame({
        'Accuracy': acc_top4[present_labels],
        'Precision': prec_top4[present_labels],
        'Recall': rec_top4[present_labels],
        'F1-score': f1_top4[present_labels],
        'TN': tn_top4[present_labels],
        'Support': support_top4[present_labels]
    }, index=present_class_names)
    
    weighted_acc_top4 = np.average(acc_top4[present_labels], weights=support_top4[present_labels])
    weighted_prec_top4 = np.average(prec_top4[present_labels], weights=support_top4[present_labels])
    weighted_rec_top4 = np.average(rec_top4[present_labels], weights=support_top4[present_labels])
    weighted_f1_top4 = np.average(f1_top4[present_labels], weights=support_top4[present_labels])
    df_top4.loc['weighted avg'] = [
        weighted_acc_top4, weighted_prec_top4, weighted_rec_top4, weighted_f1_top4,
        np.sum(tn_top4[present_labels]),
        np.sum(support_top4[present_labels])
    ]
    
    # ====================== 打印输出 ======================
    print("\n" + "="*90)
    print("Top-1 预测性能（每个类别的准确率、精确率、召回率、F1、TN）")
    print("="*90)
    print(df_top1.round(4).to_string())
    
    print("\n" + "="*90)
    print(f"Top-{topk} 预测性能（每个类别的准确率、精确率、召回率、F1、TN）")
    print("="*90)
    print(df_top4.round(4).to_string())
    
    # 总体汇总对比
    global_top1_acc = 100 * np.mean(y_true == y_pred_top1)
    global_topk_acc = 100 * np.mean(correct_topk)
    print("\n" + "="*90)
    print("总体加权平均指标对比")
    print("="*90)
    print(f"{'指标':<30} {'Top-1':>15} {f'Top-{topk}':>15}")
    print("-"*62)
    print(f"{'准确率 (Global Accuracy)':<30} {global_top1_acc:>14.2f}% {global_topk_acc:>14.2f}%")
    print(f"{'加权准确率 (Weighted Acc)':<30} {weighted_acc_top1*100:>14.2f}% {weighted_acc_top4*100:>14.2f}%")
    print(f"{'加权精确率 (Weighted Precision)':<30} {weighted_prec_top1:>15.4f} {weighted_prec_top4:>15.4f}")
    print(f"{'加权召回率 (Weighted Recall)':<30} {weighted_rec_top1:>15.4f} {weighted_rec_top4:>15.4f}")
    print(f"{'加权 F1 分数 (Weighted F1)':<30} {weighted_f1_top1:>15.4f} {weighted_f1_top4:>15.4f}")
    
    # ---------- 额外：每个类别 One-vs-Rest 准确率及混淆矩阵 ----------
    print("\n每个类别的准确率（One-vs-Rest 定义，非召回率）：")
    for i, cls_name in enumerate(present_class_names):
        label = present_labels[i]
        tp = np.sum((y_true == label) & correct_top1)
        tn = np.sum((y_true != label) & ~correct_top1)
        fp = np.sum((y_true != label) & correct_top1)
        fn = np.sum((y_true == label) & ~correct_top1)
        total = tp + tn + fp + fn
        acc = (tp + tn) / total if total > 0 else 0.0
        print(f"  {cls_name}: {acc:.4f}  (TP={tp}, TN={tn}, FP={fp}, FN={fn})")


if __name__ == "__main__":
    # ---------- 加载测试数据 ----------
    test_path = 'SVM_RF/methydeep_data_30_test_features.pkl'
    #test_path = 'tol_data/methydeep_data_30_tcga_features.pkl'  # 如果需要测试 TCGA 数据，请修改为对应路径
    #test_path = 'tol_data/methydeep_data_30_rna_features.pkl'  # 如果需要测试 RNA 数据，请修改为对应路径
    data_test = pd.read_pickle(test_path).replace(np.nan, 0)
    feature_cols = data_test.columns[:-1]
    X_test = data_test[feature_cols].values
    y_test = data_test.iloc[:, -1].values

    # 加载训练时保存的编码器
    le = LabelEncoder()
    le.classes_ = np.load('le_classes.npy', allow_pickle=True)
    y_test_encoded = le.transform(y_test)

    # 加载模型
    INPUT_SIZE = X_test.shape[1]
    HIDDEN_SIZES = [230, 192, 154, 116, 78, 40]
    model = DeepNN(INPUT_SIZE, HIDDEN_SIZES, len(le.classes_)).to(device)
    model.load_state_dict(torch.load('Methy_Model/methydeep_fold0.pth', map_location=device))
    model.eval()

    # 预测
    X_tensor = torch.FloatTensor(X_test).to(device)
    if X_tensor.dim() == 2:
        X_tensor = X_tensor.unsqueeze(1)

    with torch.no_grad():
        outputs = model(X_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).cpu().numpy()

    y_prob = probs.cpu().numpy()
    y_pred_top1 = pred_idx

    # ---------- 调用详细结果打印函数 ----------
    print_comprehensive_results(
        y_true=y_test_encoded,
        y_pred_top1=y_pred_top1,
        y_prob=y_prob,
        class_names=le.classes_,
        topk=4
    )