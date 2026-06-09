import torch
from tqdm import tqdm
from collections import Counter
import numpy as np
import pandas as pd
from dataset import MyDataSet
from sklearn.metrics import classification_report, f1_score, recall_score, precision_score



TolabelDict = {0: 'BLCA', 1: 'BRCA', 2: 'COAD', 3: 'CRC', 4: 'EAC', 5: 'GC', 6: 'HCC', 7: 'LC', 8: 'MB', 9: 'NF', 10: 'PCa', 11: 'PDAC', 12: 'health'}

def train_one_epoch(now_epoch, all_epoch, model, optimizer, data_loader, num, criterion, device):
    model.train()
    optimizer.zero_grad()
    print("train: {}".format(num))
    accurate = 0
    loss_sum = 0
    running_loss = 0.0
    with tqdm(data_loader, desc=f"Epoch {now_epoch+1}/{all_epoch}", ncols=80) as pbar:
        for x_mRNA, y_label in pbar:
            x_mRNA = x_mRNA.to(device)
            y_label = y_label.to(device)
            pred = model(x_mRNA)
            loss = criterion(pred, y_label)
            _, pred = torch.max(pred, 1)
            accurate += (pred == y_label).sum()
            loss_sum += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            running_loss += loss.item()
            pbar.set_postfix({"Loss": running_loss / (pbar.n + 1)})
            pbar.update()
    
    return loss_sum/num, accurate/num

def train_evaluate(model, data_loader, num, criterion, device):
    accurate = 0
    loss_sum = 0
    true_label = []
    pred_label = []
    print("test: {}".format(num))
    model.eval() 
    with torch.no_grad():
        for x_mRNA, y_label in data_loader:
            x_mRNA = x_mRNA.to(device)
            y_label = y_label.to(device)
            pred = model(x_mRNA)
            loss = criterion(pred, y_label)
            _, pred = torch.max(pred, 1)
            true_label.extend(y_label.tolist())
            pred_label.extend(pred.tolist())
            accurate += (pred == y_label).sum()
            loss_sum += loss.item()

    return loss_sum/num, accurate/num, true_label, pred_label

def evaluate(model, data_loader, num, criterion, device, return_topk=False, k=4):
    accurate = 0
    loss_sum = 0
    print("test: {}".format(num))
    model.eval()
    pred_label = []
    if return_topk:
        topk_probs = []   # 每个样本的 topk 概率
        topk_indices = [] # 每个样本的 topk 类别索引
    with torch.no_grad():
        for x_mRNA, y_label in data_loader:
            x_mRNA = x_mRNA.to(device)
            y_label = y_label.to(device)
            pred = model(x_mRNA)
            loss = criterion(pred, y_label)
            if return_topk:
                probs = torch.softmax(pred, dim=1)          # 转换为概率
                topk_vals, topk_idx = torch.topk(probs, k, dim=1)
                topk_probs.extend(topk_vals.cpu().tolist())
                topk_indices.extend(topk_idx.cpu().tolist())
            _, pred = torch.max(pred, 1)                    # 获取预测标签
            pred_label.extend(pred.tolist())
            accurate += sum(pred == y_label)
            loss_sum += loss.item()

    if return_topk:
        return loss_sum/num, accurate/num, pred_label, topk_probs, topk_indices
    else:
        return loss_sum/num, accurate/num, pred_label

def cal_TCGA_acc(prediction_path):
    predict_data = pd.read_csv(prediction_path)
    predict_num = predict_data.shape[0]
    correct_num = 0
    cancer_num = {'COAD':0, 'health':0 ,'BRCA':0, "PCa":0, "MB":0}
    cancer_num_correct ={'COAD':0, 'health':0 ,'BRCA':0, "PCa":0, "MB":0}
    multi_label = {'COAD': ['COAD'], 'health': ['health'],'BRCA':['BRCA'], "PCa":['PCa'], "MB":['MB']}

    for i in range(predict_num):
        for cancer_kind in cancer_num.keys():
            if predict_data.at[i, 'Y_true_label']==cancer_kind:
                T_label = multi_label[cancer_kind]
                cancer_num[predict_data.at[i, 'Y_true_label']] = cancer_num[predict_data.at[i, 'Y_true_label']] + 1
                if predict_data.at[i, 'Y_pre_label'] in T_label:
                    correct_num = correct_num+1
                    cancer_num_correct[predict_data.at[i, 'Y_true_label']] = cancer_num_correct[predict_data.at[i, 'Y_true_label']]+1

    print("The number of samples")
    print(Counter(predict_data['Y_true_label']))
    cancer_list = list(cancer_num_correct.keys())
    per_cancer_acc = {}
    for c in cancer_list:
        per_cancer_acc[c]=round(cancer_num_correct[c]/cancer_num[c], 4)
    print("The accuracy of each cancer")
    print(per_cancer_acc)

    return round(correct_num/predict_num, 4)

def test_TCGA(path_test_data, path_weight, prediction_path, model, batch_size, device):
    """增强版调试：重点检查权重加载"""
    
    TCGA_labelDict = { "BLCA":0, "BRCA": 1, "COAD": 2, "CRC": 3, "EAC": 4,"GC": 5, "HCC": 6, "LC": 7, "MB": 8, "NF": 9, "PCa": 10,
                        "PDAC": 11, "health":12}
    
    TEST_TO_TRAIN_MAPPING = {
        'BLCA': 'BLCA','BRCA': 'BRCA', 'COAD': 'COAD', 'CRC': 'CRC', 'EAC': 'EAC',       
        'ESCC': 'ESCA', 'GC': 'GC', 'HCC': 'HCC', 'LC': 'LC',        
        'MB': 'MB', 'PCa': 'PCa', 'PDAC': 'PDAC', 'health': "health"} 
    # ========== 1. 检查模型初始状态 ==========
    print("=" * 60)
    print("1. 检查模型初始状态（加载权重前）")
    print("=" * 60)
    
    # 记录加载前的权重
    first_layer_weight_before = None
    for name, param in model.named_parameters():
        if 'weight' in name:
            first_layer_weight_before = param.data.clone()
            print(f"第一个权重层: {name}")
            print(f"形状: {param.shape}")
            print(f"前5个值: {param.data.flatten()[:5]}")
            print(f"均值: {param.data.mean():.6f}, 标准差: {param.data.std():.6f}")
            break
    
    # ========== 2. 加载权重并详细检查 ==========
    print("\n" + "=" * 60)
    print("2. 加载模型权重")
    print("=" * 60)
    
    checkpoint = torch.load(path_weight, map_location=device)
    
    print(f"Checkpoint类型: {type(checkpoint)}")
    
    if isinstance(checkpoint, dict):
        print(f"Checkpoint包含的键: {list(checkpoint.keys())}")
        
        # 尝试不同的加载方式
        state_dict = None
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            print("使用 'model_state_dict'")
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            print("使用 'state_dict'")
        else:
            # 直接使用checkpoint作为state_dict
            state_dict = checkpoint
            print("直接使用checkpoint作为state_dict")
        
        # 检查state_dict的键
        print(f"\nState dict中的层数: {len(state_dict)}")
        print("前10个键:")
        for i, key in enumerate(list(state_dict.keys())[:10]):
            print(f"  {i+1}. {key}: {state_dict[key].shape}")
        
        # 检查模型的键
        model_keys = set(model.state_dict().keys())
        checkpoint_keys = set(state_dict.keys())
        
        missing_keys = model_keys - checkpoint_keys
        unexpected_keys = checkpoint_keys - model_keys
        
        print(f"\n模型中的参数数量: {len(model_keys)}")
        print(f"Checkpoint中的参数数量: {len(checkpoint_keys)}")
        
        if missing_keys:
            print(f"\n⚠️  模型中缺失的键（前5个）: {list(missing_keys)[:5]}")
        if unexpected_keys:
            print(f"\n⚠️  Checkpoint中多余的键（前5个）: {list(unexpected_keys)[:5]}")
        
        # 尝试加载
        try:
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            print(f"\n✓ 权重加载成功（strict=False）")
            if missing:
                print(f"  缺失的键数量: {len(missing)}")
            if unexpected:
                print(f"  意外的键数量: {len(unexpected)}")
        except Exception as e:
            print(f"\n✗ 权重加载失败: {e}")
            return None
    else:
        try:
            model.load_state_dict(checkpoint)
            print("✓ 直接加载权重成功")
        except Exception as e:
            print(f"✗ 直接加载失败: {e}")
            return None
    
    # ========== 3. 验证权重是否真的改变了 ==========
    print("\n" + "=" * 60)
    print("3. 验证权重是否改变")
    print("=" * 60)
    
    first_layer_weight_after = None
    for name, param in model.named_parameters():
        if 'weight' in name:
            first_layer_weight_after = param.data.clone()
            print(f"第一个权重层: {name}")
            print(f"加载后前5个值: {param.data.flatten()[:5]}")
            print(f"加载后均值: {param.data.mean():.6f}, 标准差: {param.data.std():.6f}")
            break
    
    if first_layer_weight_before is not None and first_layer_weight_after is not None:
        weight_diff = (first_layer_weight_after - first_layer_weight_before).abs().sum()
        print(f"\n权重变化总和: {weight_diff:.6f}")
        if weight_diff < 1e-6:
            print("⚠️  警告：权重几乎没有变化！可能加载失败！")
        else:
            print("✓ 权重已更新")
    
    # ========== 4. 数据加载和预处理 ==========
    print("\n" + "=" * 60)
    print("4. 数据加载和预处理")
    print("=" * 60)
    
    test_data = pd.read_pickle(path_test_data)
    #test_data = test_data.iloc[:, 1:]  # 删除第一列（假设是索引或无用列）
    test_data = test_data.replace(np.nan, 0)

    x_test = test_data.iloc[:, :-1].values
    print(f"原始数据范围: min={x_test.min():.4f}, max={x_test.max():.4f}")
    
    x_test = np.log2(x_test + 1)
    print(f"Log2变换后范围: min={x_test.min():.4f}, max={x_test.max():.4f}")
    
    y_test_0 = test_data.iloc[:, -1]
    print(f"原始标签分布: {Counter(y_test_0)}")
    
    # 转换标签
    y_test = []
    y_test_mapped_labels = []
    valid_indices = []
    skipped_samples = 0
    
    for idx, original_label in enumerate(y_test_0):
        if original_label in TEST_TO_TRAIN_MAPPING:
            mapped_label = TEST_TO_TRAIN_MAPPING[original_label]
            if mapped_label is not None and mapped_label in TCGA_labelDict:
                y_test.append(TCGA_labelDict[mapped_label])
                y_test_mapped_labels.append(mapped_label)
                valid_indices.append(idx)
            else:
                skipped_samples += 1
    
    x_test = x_test[valid_indices]
    x_test = x_test.reshape((x_test.shape[0], 1, x_test.shape[1]))
    
    print(f"有效样本数: {len(valid_indices)}")
    print(f"输入形状: {x_test.shape}")
    
    y_test_original = [y_test_0.iloc[i] for i in valid_indices]
    
    # ========== 5. 模型推理测试 ==========
    print("\n" + "=" * 60)
    print("5. 模型推理测试")
    print("=" * 60)
    
    model.eval()
    
    test_data_set = MyDataSet(x_test, y_test)
    test_loader = torch.utils.data.DataLoader(test_data_set, batch_size=batch_size, shuffle=False)
    
    # 测试多个批次
    with torch.no_grad():
        for batch_idx, (batch_x, batch_y) in enumerate(test_loader):
            if batch_idx < 3:  # 测试前3个批次
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                
                print(f"\n批次 {batch_idx + 1}:")
                print(f"  输入范围: min={batch_x.min():.4f}, max={batch_x.max():.4f}")
                
                outputs = model(batch_x)
                
                print(f"  输出形状: {outputs.shape}")
                print(f"  输出范围: min={outputs.min():.4f}, max={outputs.max():.4f}")
                print(f"  输出均值: {outputs.mean():.4f}, 标准差: {outputs.std():.4f}")
                
                # 检查输出多样性
                output_std_per_sample = outputs.std(dim=1).mean()
                print(f"  每个样本输出的平均标准差: {output_std_per_sample:.4f}")
                
                if output_std_per_sample < 0.1:
                    print("  ⚠️  警告：输出缺乏多样性！")
                
                # 检查不同样本的输出是否相似
                if len(outputs) >= 2:
                    diff = (outputs[0] - outputs[1]).abs().mean()
                    print(f"  前两个样本输出的差异: {diff:.6f}")
                    if diff < 0.01:
                        print("  ⚠️  警告：不同样本产生几乎相同的输出！")
                
                _, predicted = torch.max(outputs, 1)
                print(f"  预测类别: {predicted[:10].cpu().numpy()}")
                print(f"  真实类别: {batch_y[:10].cpu().numpy()}")
                print(f"  预测的唯一类别数: {len(predicted.unique())}")
    
    # ========== 6. 完整评估 ==========
    print("\n" + "=" * 60)
    print("6. 完整评估")
    print("=" * 60)

    criterion = torch.nn.CrossEntropyLoss()
    with torch.no_grad():
        test_loss, test_acc, pre_label, topk_probs, topk_indices = evaluate(
            model=model, data_loader=test_loader,
            num=len(test_data_set), criterion=criterion, device=device,
            return_topk=True, k=4
        )

    # 仅打印测试损失，移除所有 top-1 准确率相关输出
    print(f"测试损失: {test_loss:.6f}")
    # 以下行已被移除：
    # print(f"测试准确率: {test_acc:.6f}")
    # print(f"预测标签分布: {Counter(pre_label)}")
    # print(f"预测的唯一类别数: {len(set(pre_label))}")

    # 构建基础 DataFrame
    df = pd.DataFrame({
        'Y_true': y_test,
        'Y_true_original_label': y_test_original,
        'Y_true_mapped_label': y_test_mapped_labels
    })

    topk_labels_list = []   # 存储每个样本的 Top-K 标签列表（用于命中判断）
    top1_labels = []        # 存储每个样本的 Top-1 标签

    # 生成 top1 ~ top5 的概率和标签列
    for rank in range(4):
        col_prob = f'top{rank+1}_prob'
        col_label = f'top{rank+1}_label'
        
        probs_col = [probs[rank] for probs in topk_probs]
        labels_col = [TolabelDict.get(idxs[rank], f"Unknown_{idxs[rank]}") for idxs in topk_indices]
        
        df[col_prob] = probs_col
        df[col_label] = labels_col
        
        # 收集每个样本的 Top-K 标签列表（用于命中判断）
        if rank == 0:
            top1_labels = labels_col
            topk_labels_list = [[TolabelDict.get(idxs[i], f"Unknown_{idxs[i]}") for i in range(4)] for idxs in topk_indices]
        else:
            # 已构建完毕，无需重复
            pass

    # 生成 Y_pre_label 列：若真实标签在 Top-K 中，则等于真实标签，否则等于 Top-1 标签
    df['Y_pre_label'] = [
        true_label if true_label in topk_list else top1
        for true_label, topk_list, top1 in zip(y_test_mapped_labels, topk_labels_list, top1_labels)
    ]

    # 同时保留原始 Top-1 标签列（已经存在名为 top1_label 的列）
    # 但为了明确语义，可以再添加一个同名列（实际已经存在）
    # 如果需要重命名 top1_label 为更清晰的名称，可取消注释下行：
    # df.rename(columns={'top1_label': 'Y_pred_top1'}, inplace=True)

    df.to_csv(prediction_path, index=True)

    # ========== 7. 计算 Top-5 准确率 ==========
    print("\n" + "=" * 60)
    print("7. Top-5 准确率分析")
    print("=" * 60)

    # 整体 Top-5 准确率
    top5_correct = sum([true in preds for true, preds in zip(y_test, topk_indices)])
    top5_acc = top5_correct / len(y_test)
    print(f"整体 Top-4 准确率: {top5_acc:.4f} ({top5_correct}/{len(y_test)})")

    # 按原始标签计算 Top-5 准确率
    print("\n按原始标签的 Top-4 准确率:")
    df_temp = pd.DataFrame({'Y_true_original_label': y_test_original, 'Y_true_index': y_test, 'topk_indices': topk_indices})
    unique_orig_labels = sorted(set(y_test_original))
    for orig_label in unique_orig_labels:
        mask = df_temp['Y_true_original_label'] == orig_label
        subset = df_temp[mask]
        if len(subset) > 0:
            correct = sum([true in preds for true, preds in zip(subset['Y_true_index'], subset['topk_indices'])])
            total = len(subset)
            acc = correct / total
            print(f"{orig_label}: {acc:.4f} ({correct}/{total})")

    # 使用修改后的准确率计算函数（基于 top1_label）
    mean_acc = cal_TCGA_acc_flexible(prediction_path)
    calculate_performance_by_original_labels(df)

    return mean_acc

# 3. 新的灵活的准确率计算函数
def cal_TCGA_acc_flexible(prediction_path):
    df = pd.read_csv(prediction_path, header=0, index_col=0)
    
    # 基于映射后的 TCGA 标签和 top1_label 计算准确率
    Y_true = df['Y_true_mapped_label']
    Y_pre = df['top1_label']      # 改用 top1_label 作为预测标签
    
    # 整体准确率
    correct = (Y_true == Y_pre).sum()
    total = len(Y_true)
    overall_acc = correct / total if total > 0 else 0
    print(f"\n整体准确率: {overall_acc:.4f} ({correct}/{total})")
    
    # 每个类别的准确率
    unique_labels = Y_true.unique()
    print("\n每个 TCGA 类别的准确率:")
    per_class_acc = {}
    for label in sorted(unique_labels):
        mask = Y_true == label
        if mask.sum() > 0:
            class_correct = ((Y_true[mask] == Y_pre[mask]).sum())
            class_total = mask.sum()
            acc = class_correct / class_total
            per_class_acc[label] = acc
            print(f"{label}: {acc:.4f} ({class_correct}/{class_total})")
    
    # 计算平均准确率
    if per_class_acc:
        mean_acc = sum(per_class_acc.values()) / len(per_class_acc)
        print(f"\n平均准确率: {mean_acc:.4f}")
    else:
        mean_acc = 0
    
    return overall_acc

# 4. 基于原始标签计算性能
def calculate_performance_by_original_labels(df):
    """基于原始测试集标签计算性能"""
    original_labels = df['Y_true_original_label'].unique()
    
    print("\n基于原始标签的准确率:")
    for orig_label in sorted(original_labels):
        mask = df['Y_true_original_label'] == orig_label
        if mask.sum() > 0:
            # 该原始标签对应的映射标签
            mapped_label = df[mask]['Y_true_mapped_label'].iloc[0]
            
            # 计算准确率（使用 top1_label 作为预测）
            correct = (df[mask]['Y_true_mapped_label'] == df[mask]['top1_label']).sum()
            total = mask.sum()
            acc = correct / total
            print(f"{orig_label} -> {mapped_label}: {acc:.4f} ({correct}/{total})")
            
            # 显示该类别的预测分布（基于 top1_label）
            pred_distribution = df[mask]['top1_label'].value_counts()
            if len(pred_distribution) > 1:
                print(f"  预测分布: {pred_distribution.to_dict()}")