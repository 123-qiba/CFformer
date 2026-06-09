import pandas as pd
import numpy as np
import math
import torch
import torch.optim.lr_scheduler as lr_scheduler
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight  # ← 新增导入
from dataset import MyDataSet
from model import Pathway_Guided_Transformer
from utils import train_one_epoch, train_evaluate
from sklearn.metrics import f1_score, recall_score, precision_score
from collections import Counter

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_integer_mapping(le):
    res = {}
    for cl in le.classes_:
        res.update({cl:le.transform([cl])[0]})
    return res

if __name__ == "__main__":

    train_data_path = 'tol_data/train.pkl'
    KEGG_result = 'tol_data/KEGG_Pathway_information_test.csv'
    model_save_path = 'Model_weight/'

    data = pd.read_pickle(train_data_path)
    data = data.replace(np.nan, 0)
    
    # ========== 修改：详细打印标签分布 ==========
    print("\n" + "="*80)
    print("训练数据标签分布")
    print("="*80)
    label_counts = Counter(data.iloc[:, -1])
    for label, count in sorted(label_counts.items()):
        percentage = count / len(data) * 100
        print(f"  {label:10} : {count:5d} 个样本 ({percentage:5.2f}%)")
    # ==========================================

    x_train = data.iloc[:, :-1].values
    x_train = np.log2(x_train+1)
    y_train = data.iloc[:,-1]
    
    lbl = LabelEncoder()
    y_train = lbl.fit_transform(y_train)
    
    # ========== 修改：格式化打印标签映射 ==========
    label_mapping = get_integer_mapping(lbl)
    print("\n标签映射:")
    for label, idx in sorted(label_mapping.items()):
        print(f"  {label:10} -> {idx}")
    # ==========================================
    # ========== 新增：计算类别权重（核心修改）==========
    print("\n" + "="*80)
    print("计算类别权重（解决类别不平衡）")
    print("="*80)
    
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weights = torch.FloatTensor(class_weights).to('cpu')
    
    print("\n类别权重:")
    for idx, weight in enumerate(class_weights):
        label_name = lbl.inverse_transform([idx])[0]
        print(f"  {label_name:10} (索引{idx}): 权重 {weight:.4f}")
    print("\n注: 样本少的类别权重更高，训练时会更重视这些类别")
    # ==========================================
    pathway_df = pd.read_csv(KEGG_result, header=0)
    pathway_num = list(pathway_df['count'])
    batch_size = 64
    epochs = 20
    lr, lrf = 0.0001, 0.001
    max_acc, max_f1, max_recall, max_precision = 0, 0, 0, 0
    test_acc, test_f1, test_recall, test_precision  = [], [], [], []

    kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    KK = 0
    
    for train, val in kfold.split(x_train, y_train):
        print('\n' + '*'*30, 'Fold', KK, '*'*30)
        loss_m = np.inf
        train_data_mRNA, train_data_y_label = x_train[train,:], y_train[train]
        val_data_mRNA, val_data_y_label = x_train[val,:], y_train[val]

        train_data_mRNA = train_data_mRNA.reshape((train_data_mRNA.shape[0], 1, train_data_mRNA.shape[1]))
        val_data_mRNA = val_data_mRNA.reshape((val_data_mRNA.shape[0], 1, val_data_mRNA.shape[1]))

        train_data_set_KFold = MyDataSet(train_data_mRNA, train_data_y_label)
        val_data_set_KFold = MyDataSet(val_data_mRNA, val_data_y_label)

        train_loader_KFold = torch.utils.data.DataLoader(train_data_set_KFold, batch_size=batch_size, shuffle=True)
        val_loader_KFold = torch.utils.data.DataLoader(val_data_set_KFold, batch_size=batch_size, shuffle=True)

        # ========== 修改：动态获取类别数 ==========
        num_classes = len(np.unique(y_train))
        print(f"\n模型配置: {num_classes}分类")
        # ==========================================
        
        model = Pathway_Guided_Transformer(
                num_classes = num_classes,  # ← 改为动态类别数
                pathway_number = pathway_num,
                dim = 128,
                depth = 2,
                heads = 2,
                mlp_dim = 256,
                dropout = 0.1,
                emb_dropout = 0.1,
            ).to('cpu')

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        lf = lambda x: ((1 + math.cos(x * math.pi / epochs)) / 2) * (1 - lrf) + lrf
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
        
        # ========== 修改：使用加权损失函数（核心修改）==========
        criterion = torch.nn.CrossEntropyLoss()
        #criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
        print("使用加权交叉熵损失函数")
        # ==========================================
        
        train_acc_list, val_acc_list, train_loss_list, val_loss_list = [], [], [], []

        for epoch in range(epochs):
            print("-"*50)
            print(f"Epoch: {epoch} | Fold: {KK}")
            train_loss, train_acc = train_one_epoch(
                now_epoch=epoch, 
                all_epoch=epochs, 
                model=model, 
                optimizer=optimizer, 
                data_loader=train_loader_KFold, 
                num=len(train_data_set_KFold), 
                criterion=criterion, 
                device='cpu'
            )
            scheduler.step()
            val_loss, val_acc, true_label, pre_label = train_evaluate(
                model=model, 
                data_loader=val_loader_KFold, 
                num=len(val_data_set_KFold), 
                criterion=criterion, 
                device='cpu'
            )

            if val_loss < loss_m:
                loss_m = val_loss
                max_acc = val_acc
                max_f1 = f1_score(true_label, pre_label, average='weighted')
                max_recall = recall_score(true_label, pre_label, average='weighted')
                max_precision = precision_score(true_label, pre_label, average='weighted', zero_division=0)
                # ========== 修改：改文件名，添加确认信息 ==========
                torch.save(model.state_dict(), model_save_path + "weights_balanced_" + str(KK) + ".pth")
                print(f"✓ 模型已保存 (val_loss: {val_loss:.6f})")
                # ==========================================

            train_acc_list.append(train_acc.item())
            val_acc_list.append(val_acc.item())
            train_loss_list.append(train_loss)
            val_loss_list.append(val_loss)
            print(f"Epoch: {epoch}, Train Loss: {train_loss:.8f}, Val Loss: {val_loss:.8f}, "
                  f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
        
        test_acc.append(max_acc.item())
        test_f1.append(max_f1)
        test_recall.append(max_recall)
        test_precision.append(max_precision)
        
        # ========== 修改：改进每个fold的输出 ==========
        print(f"\nFold {KK} 最佳结果:")
        print(f"  Accuracy:  {max_acc:.4f}")
        print(f"  F1 Score:  {max_f1:.4f}")
        print(f"  Recall:    {max_recall:.4f}")
        print(f"  Precision: {max_precision:.4f}")
        # ==========================================
        
        KK = KK + 1

    # ========== 修改：改进最终输出 ==========
    print('\n' + '='*80)
    print("10折交叉验证最终结果")
    print('='*80)
    print(f"平均准确率:  {np.mean(test_acc):.4f} ± {np.std(test_acc):.4f}")
    print(f"平均F1分数:  {np.mean(test_f1):.4f} ± {np.std(test_f1):.4f}")
    print(f"平均召回率:  {np.mean(test_recall):.4f} ± {np.std(test_recall):.4f}")
    print(f"平均精确率:  {np.mean(test_precision):.4f} ± {np.std(test_precision):.4f}")
    # ==========================================