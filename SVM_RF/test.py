import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import f1_score, recall_score, precision_score, classification_report
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

import xgboost as xgb
from xgboost import XGBClassifier

# -------------------- 评估函数（通用，支持 topk 参数）--------------------
def evaluate_predictions(y_true, y_prob, num_classes, class_names=None, topk=4):
    n_samples = len(y_true)
    y_pred_top1 = np.argmax(y_prob, axis=1)
    class_counts = np.bincount(y_true, minlength=num_classes)
    
    # ---------- Top-1 每类准确率（含 TN） ----------
    top1_correct = (y_pred_top1 == y_true)  # 每个样本是否预测正确
    top1_accuracy_per_class = np.zeros(num_classes)
    for c in range(num_classes):
        # TP_c: 真实为 c 且预测正确
        tp_c = np.sum((y_true == c) & top1_correct)
        # TN_c: 真实非 c 且预测非 c
        tn_c = np.sum((y_true != c) & (y_pred_top1 != c))
        top1_accuracy_per_class[c] = (tp_c + tn_c) / n_samples if n_samples > 0 else 0
    
    # ---------- Top-k 预测与命中 ----------
    topk_pred = np.argsort(y_prob, axis=1)[:, -topk:]  # shape: (n_samples, topk)
    topk_hit = np.array([y_true[i] in topk_pred[i] for i in range(n_samples)])
    
    # ---------- Top-k 每类准确率（含 TN） ----------
    topk_accuracy_per_class = np.zeros(num_classes)
    for c in range(num_classes):
        # TP_c: 真实为 c 且命中 Top-k
        tp_c = np.sum((y_true == c) & topk_hit)
        # TN_c: 真实非 c 且 Top-k 中不包含 c
        tn_c = np.sum((y_true != c) & ~np.any(topk_pred == c, axis=1))
        topk_accuracy_per_class[c] = (tp_c + tn_c) / n_samples if n_samples > 0 else 0
    
    # ---------- 原有的 Top-k TP/FP/FN 统计（用于精确率/召回率/F1） ----------
    tp = np.zeros(num_classes)
    fp = np.zeros(num_classes)
    fn = np.zeros(num_classes)
    for i in range(n_samples):
        true_c = y_true[i]
        if true_c not in topk_pred[i]:
            fn[true_c] += 1
        for pred_c in topk_pred[i]:
            if pred_c == true_c:
                tp[pred_c] += 1
            else:
                fp[pred_c] += 1
    
    precision_per_class = np.zeros(num_classes)
    recall_per_class = np.zeros(num_classes)
    f1_per_class = np.zeros(num_classes)
    for c in range(num_classes):
        if tp[c] + fp[c] > 0:
            precision_per_class[c] = tp[c] / (tp[c] + fp[c])
        if tp[c] + fn[c] > 0:
            recall_per_class[c] = tp[c] / (tp[c] + fn[c])
        if precision_per_class[c] + recall_per_class[c] > 0:
            f1_per_class[c] = 2 * precision_per_class[c] * recall_per_class[c] / (precision_per_class[c] + recall_per_class[c])
    
    # 整体准确率
    top1_accuracy = 100 * np.mean(top1_correct)
    topk_accuracy = 100 * np.mean(topk_hit)
    
    # 加权/宏平均指标
    macro_precision = np.mean(precision_per_class)
    macro_recall = np.mean(recall_per_class)
    macro_f1 = np.mean(f1_per_class)
    weighted_precision = np.average(precision_per_class, weights=class_counts)
    weighted_recall = np.average(recall_per_class, weights=class_counts)
    weighted_f1 = np.average(f1_per_class, weights=class_counts)
    
    top1_f1 = f1_score(y_true, y_pred_top1, average='weighted', zero_division=0)
    top1_recall = recall_score(y_true, y_pred_top1, average='weighted', zero_division=0)
    top1_precision = precision_score(y_true, y_pred_top1, average='weighted', zero_division=0)
    
    return {
        'top1_accuracy': top1_accuracy,
        'topk_accuracy': topk_accuracy,
        'top1_accuracy_per_class': top1_accuracy_per_class,   # 新：Top‑1 每类准确率（含 TN）
        'topk_accuracy_per_class': topk_accuracy_per_class,   # 新：Top‑k 每类准确率（含 TN）
        'top1_f1': top1_f1,
        'top1_recall': top1_recall,
        'top1_precision': top1_precision,
        'topk_macro_f1': macro_f1,
        'topk_macro_recall': macro_recall,
        'topk_macro_precision': macro_precision,
        'topk_weighted_f1': weighted_f1,
        'topk_weighted_recall': weighted_recall,
        'topk_weighted_precision': weighted_precision,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'support_per_class': class_counts,
        'y_true': y_true,
        'y_pred_top1': y_pred_top1,
        'y_prob': y_prob
    }

# -------------------- 打印每个类别指标的表格函数 --------------------
def print_per_class_table(results, class_names, model_name, topk=4):
    df = pd.DataFrame({
        'Class': class_names,
        'Support': results['support_per_class'],
        'Top-1 Accuracy': results['top1_accuracy_per_class'],
        f'Top-{topk} Accuracy': results['topk_accuracy_per_class'],
        f'Top-{topk} Precision': results['precision_per_class'],
        f'Top-{topk} Recall': results['recall_per_class'],
        f'Top-{topk} F1': results['f1_per_class']
    })
    # 只保留有样本的类别
    df = df[df['Support'] > 0].reset_index(drop=True)
    
    # 格式化百分比
    metric_cols = ['Top-1 Accuracy', f'Top-{topk} Accuracy', f'Top-{topk} Precision',
                   f'Top-{topk} Recall', f'Top-{topk} F1']
    for col in metric_cols:
        df[col] = df[col].apply(lambda x: f"{x*100:.2f}%" if not pd.isna(x) else "N/A")
    
    print(f"\n{'='*80}")
    print(f"{model_name} - 每个类别的指标（准确率基于 TP+TN / 总样本）")
    print(f"{'='*80}")
    print(df.to_string(index=False))
    return df
# -------------------- 模型训练函数 --------------------

def train_svm(x_train, y_train, x_test, y_test, num_classes):
    """训练 SVM 分类器"""
    print("\n[训练 SVM]")
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    
    svm = SVC(kernel='rbf', C=1000, gamma=10, probability=True, random_state=30)
    svm.fit(x_train_scaled, y_train)
    y_prob = svm.predict_proba(x_test_scaled)
    results = evaluate_predictions(y_test, y_prob, num_classes, topk=4)
    return results


def train_rf(x_train, y_train, x_test, y_test, num_classes):
    """训练随机森林分类器"""
    print("\n[训练 随机森林]")
    rf = RandomForestClassifier(
        n_estimators=200,           # 减少树的数量
        max_depth=20,
        max_features=None,        # 限制特征数量，使每棵树更简单
        min_samples_split=30,      # 节点分裂需要至少20个样本
        min_samples_leaf=15,       # 叶节点至少包含10个样本
        random_state=42,
        n_jobs=-1
    )
    rf.fit(x_train, y_train)
    y_prob = rf.predict_proba(x_test)
    results = evaluate_predictions(y_test, y_prob, num_classes, topk=4)
    return results

def train_xgb(x_train, y_train, x_test, y_test, num_classes):
    """训练 XGBoost 分类器"""
    print("\n[训练 XGBoost]")
    xgb_model = XGBClassifier(
        n_estimators=10,               # 大幅减少树的数量（原100）
        learning_rate=0.01,            # 保持较小学习率，配合较少迭代次数进一步降低拟合能力
        max_depth=2,                   # 限制树的深度为2（原6），使每棵树非常简单
        subsample=0.5,                 # 每棵树只使用50%的样本，引入随机性降低过拟合风险
        colsample_bytree=0.5,          # 每棵树只使用50%的特征
        reg_lambda=10.0,               # L2正则化项，增大以惩罚复杂模型（默认1）
        reg_alpha=5.0,                 # L1正则化项，增大以促进稀疏性（默认0）
        min_child_weight=10,           # 叶子节点最小样本权重和，限制分裂（默认1）
        random_state=42,
        use_label_encoder=False,
        eval_metric='mlogloss',
        verbosity=0
    )
    xgb_model.fit(x_train, y_train)
    y_prob = xgb_model.predict_proba(x_test)
    results = evaluate_predictions(y_test, y_prob, num_classes, topk=4)
    return results

# -------------------- 主程序 --------------------
if __name__ == "__main__":
    # 数据路径（请根据实际情况修改）
    train_data_path = '../tol_data/train.pkl'
    test_data_path = '../tol_data/test.pkl'
    #test_data_path = '../tol_data/TCGA.pkl'  # 如果需要测试 TCGA 数据，请修改为对应路径
    #test_data_path = '../tol_data/rna.pkl'  # 如果需要测试 RNA 数据，请修改为对应路径

    # 加载训练数据
    print("加载训练数据...")
    data = pd.read_pickle(train_data_path)
    data = data.replace(np.nan, 0)
    
    # 训练数据预处理
    x_train = data.iloc[:, :-1].values
    x_train = np.log2(x_train + 1)
    y_train = data.iloc[:, -1]
    
    # 标签编码
    lbl = LabelEncoder()
    y_train_encoded = lbl.fit_transform(y_train)
    num_classes = len(lbl.classes_)
    class_names = lbl.classes_
    
    # 加载测试数据
    print("加载测试数据...")
    test_data = pd.read_pickle(test_data_path)
    test_data = test_data.replace(np.nan, 0)
    
    x_test = test_data.iloc[:, :-1].values
    x_test = np.log2(x_test + 1)
    y_test = test_data.iloc[:, -1]
    
    # 过滤未知标签
    y_test_encoded = []
    valid_indices = []
    for i, label in enumerate(y_test):
        if label in lbl.classes_:
            y_test_encoded.append(lbl.transform([label])[0])
            valid_indices.append(i)
    y_test_encoded = np.array(y_test_encoded)
    x_test = x_test[valid_indices]
    
    print(f"训练集样本数: {x_train.shape[0]}, 特征数: {x_train.shape[1]}")
    print(f"测试集样本数: {x_test.shape[0]}")
    print(f"类别数: {num_classes}")
    print("类别名称:", list(class_names))
    
    # 定义要训练的模型列表
    models = [
        ("SVM", train_svm),
        ("随机森林", train_rf),
        ("XGBoost", train_xgb),
    ]
    
    all_results = {}
    topk_value = 4  # 可在此统一修改 Top-K 值
    
    for name, train_func in models:
        try:
            results = train_func(x_train, y_train_encoded, x_test, y_test_encoded, num_classes)
            all_results[name] = results
            
            print(f"\n{'-'*50}")
            print(f"{name} 测试结果:")
            print(f"  Top-1 准确率: {results['top1_accuracy']:.2f}%")
            print(f"  Top-{topk_value} 准确率: {results['topk_accuracy']:.2f}%")
            print(f"  Top-1 加权 F1: {results['top1_f1']:.4f}")
            print(f"  Top-{topk_value} 加权 F1: {results['topk_weighted_f1']:.4f}")
            print(f"  Top-{topk_value} 宏平均 F1: {results['topk_macro_f1']:.4f}")
            
            # 打印每个类别的 Top-1 分类报告（原有功能保留）
            from sklearn.metrics import classification_report
            unique_labels = np.unique(results['y_true'])
            target_names = [class_names[i] for i in unique_labels]
            print(f"\n{name} - 每个类别的精确率/召回率/F1-score (Top-1 预测):")
            print(classification_report(results['y_true'], results['y_pred_top1'],
                                        labels=unique_labels, target_names=target_names,
                                        digits=4, zero_division=0))
            
            # 新增：打印每个类别的 Top-k 指标表格
            print_per_class_table(results, class_names, name, topk=topk_value)
            
        except Exception as e:
            print(f"{name} 训练失败: {e}")
            import traceback
            traceback.print_exc()
    
    # 汇总比较
    print("\n" + "="*80)
    print("所有模型结果汇总")
    print("="*80)
    for name, res in all_results.items():
        print(f"\n{name}:")
        print(f"  Top-1 Acc: {res['top1_accuracy']:.2f}% | Top-{topk_value} Acc: {res['topk_accuracy']:.2f}%")
        print(f"  Top-1 F1 (weighted): {res['top1_f1']:.4f}")
        print(f"  Top-{topk_value} F1 (weighted): {res['topk_weighted_f1']:.4f} | Top-{topk_value} F1 (macro): {res['topk_macro_f1']:.4f}")