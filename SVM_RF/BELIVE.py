import pandas as pd
import numpy as np
from sklearn.svm import LinearSVC, SVC  # 添加 SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import f1_score, recall_score, precision_score  # 添加缺失的指标函数
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
import warnings
warnings.filterwarnings('ignore')

# -------------------- 评估函数（通用，支持 topk 参数）--------------------
def evaluate_predictions(y_true, y_prob, num_classes, class_names=None, topk=1):
    """
    根据真实标签和预测概率计算 Top-1 / Top-k 准确率以及基于 Top-k 的类别级指标。
    
    参数:
        y_true: 真实标签数组，形状 (n_samples,)
        y_prob: 预测概率数组，形状 (n_samples, num_classes)
        num_classes: 类别总数
        class_names: 类别名称列表（用于打印）
        topk: 考虑的 top 个数（默认为 4）
    
    返回:
        dict: 包含各项指标的字典
    """
    n_samples = len(y_true)
    y_pred_top1 = np.argmax(y_prob, axis=1)
    
    # Top-1 准确率
    top1_correct = np.sum(y_pred_top1 == y_true)
    top1_accuracy = 100 * top1_correct / n_samples
    
    # Top-k 准确率（k = topk）
    topk_pred = np.argsort(y_prob, axis=1)[:, -topk:]  # 取最大的 k 个索引
    topk_correct = 0
    for i in range(n_samples):
        if y_true[i] in topk_pred[i]:
            topk_correct += 1
    topk_accuracy = 100 * topk_correct / n_samples
    
    # 基于 Top-k 的 TP/FP/FN 统计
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
    
    # 计算每个类别的精确率、召回率、F1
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
    
    # 宏平均
    macro_precision = np.mean(precision_per_class)
    macro_recall = np.mean(recall_per_class)
    macro_f1 = np.mean(f1_per_class)
    
    # 加权平均（按真实样本数）
    class_counts = np.bincount(y_true, minlength=num_classes)
    weighted_precision = np.average(precision_per_class, weights=class_counts)
    weighted_recall = np.average(recall_per_class, weights=class_counts)
    weighted_f1 = np.average(f1_per_class, weights=class_counts)
    
    # 基于 Top-1 的传统加权指标（用于对比）
    top1_f1 = f1_score(y_true, y_pred_top1, average='weighted', zero_division=0)
    top1_recall = recall_score(y_true, y_pred_top1, average='weighted', zero_division=0)
    top1_precision = precision_score(y_true, y_pred_top1, average='weighted', zero_division=0)
    
    return {
        'top1_accuracy': top1_accuracy,
        'topk_accuracy': topk_accuracy,
        'top1_f1': top1_f1,
        'top1_recall': top1_recall,
        'top1_precision': top1_precision,
        'topk_macro_f1': macro_f1,
        'topk_macro_recall': macro_recall,
        'topk_macro_precision': macro_precision,
        'topk_weighted_f1': weighted_f1,
        'topk_weighted_recall': weighted_recall,
        'topk_weighted_precision': weighted_precision,
        'recall_per_class': recall_per_class,      # 每个类别的 Top-k 召回率（即该类别的 Top-k 准确率）
        'precision_per_class': precision_per_class,
        'f1_per_class': f1_per_class,
        'y_true': y_true,
        'y_pred_top1': y_pred_top1,
        'y_prob': y_prob
    }


# -------------------- 打印每个类别 Top-4 准确率的辅助函数 --------------------
def print_per_class_top4_accuracy(results, class_names):
    """
    打印每个类别的 Top-4 准确率（即召回率）
    """
    recall_per_class = results['recall_per_class']
    print("\n每个类别的 Top-4 准确率（召回率）:")
    for i, class_name in enumerate(class_names):
        print(f"  {class_name:20}: {recall_per_class[i]:.4f}")


# -------------------- BELIVE 核心函数 --------------------
def train_belive(x_train, y_train, x_test, y_test, num_classes, normal_label=None, alpha=0.01):
    """
    训练 BELIVE 分类器（基于β值的线性SVM，带特征选择）
    
    参数:
        x_train: 训练特征 (n_samples, n_features)
        y_train: 训练标签 (已编码为整数)
        x_test: 测试特征
        y_test: 测试标签
        num_classes: 类别总数
        normal_label: 正常组织的标签值（整数），如果提供则进行与正常样本的差异筛选
        alpha: FDR显著性阈值（默认0.01）
    
    返回:
        results: 包含各项指标的字典（与 evaluate_predictions 输出一致）
    """
    print("\n[训练 BELIVE]")
    n_features = x_train.shape[1]
    feature_names = [f"feature_{i}" for i in range(n_features)]  # 或从原始数据获取列名
    
    # ==================== 1. 特征选择 ====================
    selected_features = set()
    cancer_types = np.unique(y_train)
    
    # 检查是否存在正常样本
    has_normal = (normal_label is not None) and (normal_label in cancer_types)
    if has_normal:
        # 正常样本的特征（用于后续比较）
        X_normal = x_train[y_train == normal_label]
        # 从癌症类型中移除正常，仅对癌症类型进行特异性筛选
        cancer_types = cancer_types[cancer_types != normal_label]
    else:
        if normal_label is not None:
            print(f"警告: 指定的正常标签 {normal_label} 不在训练数据中，将跳过与正常的比较。")
    
    print(f"开始特征选择，共 {len(cancer_types)} 种癌症类型...")
    
    for cancer in cancer_types:
        # 当前癌症类型的样本
        X_cancer = x_train[y_train == cancer]
        
        # 其他所有癌症样本（不包括当前类型，也不包括正常）
        other_indices = (y_train != cancer)
        if has_normal:
            other_indices &= (y_train != normal_label)
        X_other = x_train[other_indices]
        
        if len(X_cancer) == 0 or len(X_other) == 0:
            print(f"  跳过癌症类型 {cancer}：样本不足")
            continue
        
        # 存储每个特征的p值（当前癌 vs 其他癌）
        pvals_vs_other = []
        # 如果有正常，也存储 vs 正常的p值
        pvals_vs_normal = [] if has_normal else None
        
        for f in range(n_features):
            # vs 其他癌症
            stat, p_other = mannwhitneyu(X_cancer[:, f], X_other[:, f], alternative='two-sided')
            pvals_vs_other.append(p_other)
            
            # vs 正常（如果存在）
            if has_normal:
                stat, p_normal = mannwhitneyu(X_cancer[:, f], X_normal[:, f], alternative='two-sided')
                pvals_vs_normal.append(p_normal)
        
        # FDR校正 vs 其他癌症
        reject_other, p_corrected_other, _, _ = multipletests(pvals_vs_other, alpha=alpha, method='fdr_bh')
        
        if has_normal:
            # FDR校正 vs 正常
            reject_normal, p_corrected_normal, _, _ = multipletests(pvals_vs_normal, alpha=alpha, method='fdr_bh')
            # 取交集：既与其他癌症显著不同，也与正常显著不同
            selected_for_cancer = [f for f in range(n_features) if reject_other[f] and reject_normal[f]]
        else:
            # 仅与其他癌症显著不同
            selected_for_cancer = [f for f in range(n_features) if reject_other[f]]
        
        selected_features.update(selected_for_cancer)
        print(f"  癌症 {cancer}: 选择了 {len(selected_for_cancer)} 个特征")
    
    if len(selected_features) == 0:
        print("警告：未选择任何特征，将使用全部特征。")
        selected_features = set(range(n_features))
    
    selected_features = sorted(selected_features)
    print(f"总共选择了 {len(selected_features)} 个特征")
    
    # 根据所选特征筛选数据
    x_train_sel = x_train[:, selected_features]
    x_test_sel = x_test[:, selected_features]
    
    # ==================== 2. 数据标准化 ====================
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_sel)
    x_test_scaled = scaler.transform(x_test_sel)
    
    # ==================== 3. 训练线性SVM ====================
    # 使用 LinearSVC 需配合 CalibratedClassifierCV 才能输出概率，为简化直接使用带线性核的 SVC
    svm = SVC(kernel='linear', probability=True, random_state=42, max_iter=10000)
    svm.fit(x_train_scaled, y_train)
    
    # ==================== 4. 预测与评估 ====================
    y_prob = svm.predict_proba(x_test_scaled)
    
    # 使用评估函数
    results = evaluate_predictions(y_test, y_prob, num_classes)
    
    # 额外存储选择的特征索引（可选）
    results['selected_features'] = selected_features
    
    return results


# -------------------- 详细结果打印函数 --------------------
def print_comprehensive_results(results, class_names):
    y_true = results['y_true']
    y_pred_top1 = results['y_pred_top1']
    y_prob = results['y_prob']
    num_classes = len(class_names)
    
    # ---------- 辅助函数 ----------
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
    
    def compute_per_class_tn(y_true, pred_correct_mask):
        tn_list = []
        for c in range(num_classes):
            tn = np.sum((y_true != c) & ~pred_correct_mask)
            tn_list.append(tn)
        return np.array(tn_list)
    
    # ====================== Top-1 ======================
    correct_top1 = (y_pred_top1 == y_true)
    acc_top1 = compute_per_class_accuracy(y_true, correct_top1)
    tn_top1 = compute_per_class_tn(y_true, correct_top1)
    
    from sklearn.metrics import classification_report
    present_labels = np.unique(y_true)
    present_class_names = [class_names[l] for l in present_labels]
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
    
    weighted_acc_top1 = np.average(acc_top1[present_labels], weights=support_top1[present_labels])
    weighted_prec_top1 = np.average(prec_top1[present_labels], weights=support_top1[present_labels])
    weighted_rec_top1 = np.average(rec_top1[present_labels], weights=support_top1[present_labels])
    weighted_f1_top1 = np.average(f1_top1[present_labels], weights=support_top1[present_labels])
    df_top1.loc['weighted avg'] = [
        weighted_acc_top1, weighted_prec_top1, weighted_rec_top1, weighted_f1_top1,
        np.sum(tn_top1[present_labels]),
        np.sum(support_top1[present_labels])
    ]
    
    # ====================== Top-4 ======================
    topk = 4
    topk_pred = np.argsort(y_prob, axis=1)[:, -topk:]
    correct_topk = np.array([y_true[i] in topk_pred[i] for i in range(len(y_true))])
    
    acc_top4 = compute_per_class_accuracy(y_true, correct_topk)
    tn_top4 = compute_per_class_tn(y_true, correct_topk)
    
    prec_top4 = results['precision_per_class']
    rec_top4 = results['recall_per_class']
    f1_top4 = results['f1_per_class']
    support_top4 = class_counts
    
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
    
    # ====================== 打印 ======================
    print("\n" + "="*90)
    print("Top-1 预测性能（每个类别的准确率、精确率、召回率、F1、TN）")
    print("="*90)
    print(df_top1.round(4).to_string())
    
    print("\n" + "="*90)
    print("Top-4 预测性能（每个类别的准确率、精确率、召回率、F1、TN）")
    print("="*90)
    print(df_top4.round(4).to_string())
    
    # 总体对比（保持不变）
    print("\n" + "="*90)
    print("总体加权平均指标对比")
    print("="*90)
    print(f"{'指标':<30} {'Top-1':>15} {'Top-4':>15}")
    print("-"*62)
    print(f"{'准确率 (Global Accuracy)':<30} {results['top1_accuracy']:>14.2f}% {results['topk_accuracy']:>14.2f}%")
    print(f"{'加权准确率 (Weighted Acc)':<30} {weighted_acc_top1*100:>14.2f}% {weighted_acc_top4*100:>14.2f}%")
    print(f"{'加权精确率 (Weighted Precision)':<30} {weighted_prec_top1:>15.4f} {weighted_prec_top4:>15.4f}")
    print(f"{'加权召回率 (Weighted Recall)':<30} {weighted_rec_top1:>15.4f} {weighted_rec_top4:>15.4f}")
    print(f"{'加权 F1 分数 (Weighted F1)':<30} {weighted_f1_top1:>15.4f} {weighted_f1_top4:>15.4f}")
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


# -------------------- 主程序 --------------------
if __name__ == "__main__":
    # 数据路径（请根据实际情况修改）
    train_data_path = '../tol_data/train.pkl'
    test_data_path = '../tol_data/test.pkl'
    # test_data_path = '../tol_data/TCGA.pkl'  # 如果需要测试 TCGA 数据，请修改为对应路径
    # test_data_path = '../tol_data/rna.pkl'  # 如果需要测试 RNA 数据，请修改为对应路径
    
    # 加载训练数据
    print("加载训练数据...")
    data = pd.read_pickle(train_data_path)
    data = data.replace(np.nan, 0)
    
    # 训练数据预处理
    x_train = data.iloc[:, :-1].values
    x_train = np.log2(x_train + 1)  # log2转换
    y_train = data.iloc[:, -1]
    
    # 标签编码
    lbl = LabelEncoder()
    y_train_encoded = lbl.fit_transform(y_train)
    num_classes = len(lbl.classes_)
    class_names = lbl.classes_
    
    # 确定正常标签的值（假设正常样本的原始标签为"normal"，请根据实际数据修改）
    normal_original_label = "normal"  # 如果数据中有正常样本，请修改为对应的字符串
    if normal_original_label in class_names:
        normal_label = lbl.transform([normal_original_label])[0]
        print(f"正常标签存在，编码为 {normal_label}")
    else:
        normal_label = None
        print("数据中未发现正常样本，将跳过与正常的比较。")
    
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
    
    # 训练 BELIVE
    results = train_belive(
        x_train, y_train_encoded, x_test, y_test_encoded, 
        num_classes, normal_label=normal_label, alpha=0.01
    )
    print_comprehensive_results(results, class_names)
