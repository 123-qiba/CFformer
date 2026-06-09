import pandas as pd
import torch
from model import Pathway_Guided_Transformer
from zfy_utils import test_TCGA
from sklearn.metrics import f1_score, recall_score, precision_score,confusion_matrix
from sklearn.metrics import classification_report


# Test data path
# path_test_data_TCGA = 'tol_data/TCGA.pkl'
# path_test_data_TCGA = 'tol_data/rna.pkl'
path_test_data_TCGA = 'tol_data/test.pkl'
# Model weight file
path_weight = 'Model_weight/weights_dim256_fold6.pth'

# prediction result
TCGA_prediction = 'Prediction_result/TCGA_prediction.csv'


device = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')
batch_size = 64
pathway_df = pd.read_csv('tol_data/KEGG_Pathway_information_test.csv', header=0)
pathway_num = list(pathway_df['count'])

model = Pathway_Guided_Transformer(
        num_classes = 13,
        pathway_number = pathway_num,
        dim = 256,
        depth = 2,
        heads = 2,
        mlp_dim = 256,
        dropout = 0.1,
        emb_dropout = 0.1,
    ).to(device)

print("*"*20, "test for TCGA", "*"*20)
TCGA_acc = test_TCGA(path_test_data_TCGA,  path_weight, TCGA_prediction, model, batch_size, device)

# 读取预测结果文件，计算 F1 和 Recall
# 注意：假设 CSV 文件中包含 'true' 和 'pred' 两列，请根据实际列名修改
pred_df = pd.read_csv(TCGA_prediction)
print(pred_df.columns)  # 确认列名

# 提取真实标签和预测标签
true_labels = pred_df['Y_true_original_label']
pred_labels = pred_df['top1_label']
# pred_labels = pred_df['Y_pre_label']  # 如果需要计算 top-4 的指标
# 计算加权平均指标（可选）
f1_weighted = f1_score(true_labels, pred_labels, average='weighted')
recall_weighted = recall_score(true_labels, pred_labels, average='weighted')

# 打印总体结果
print("*" * 50)
print(f"TCGA_acc = {TCGA_acc}")
print(f"F1 score (weighted) = {f1_weighted:.4f}")
print(f"Recall (weighted) = {recall_weighted:.4f}")

# 打印每个类别的详细指标
print("*" * 50)
print("每个类别的 Precision, Recall, F1-score, Support:")
print(classification_report(true_labels, pred_labels, digits=4))

# ---------- 新增：计算并打印每个类别的准确率 ----------
print("*" * 50)
print("每个类别的准确率 (Accuracy per class):")

# 获取所有类别标签（按排序后的列表）
labels = sorted(true_labels.unique())
# 计算混淆矩阵
cm = confusion_matrix(true_labels, pred_labels, labels=labels)
n_samples = cm.sum()  # 总样本数

for i, label in enumerate(labels):
    TP = cm[i, i]
    # TN = 所有不在第 i 行且不在第 i 列的样本数（即正确预测为非 i 类的样本）
    TN = n_samples - cm[i, :].sum() - cm[:, i].sum() + TP
    accuracy_i = (TP + TN) / n_samples
    print(f"类别 {label:12s}: Accuracy = {accuracy_i:.4f}")