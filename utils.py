import torch
from tqdm import tqdm
from collections import Counter
import numpy as np
import pandas as pd
from dataset import MyDataSet
from sklearn.metrics import classification_report, f1_score, recall_score, precision_score
# TCGA
TCGA_labelDict = {'BRCA': 0, 'COAD': 1, 'MB': 2, 'PCa': 3, 'health': 4}

# ICGC
ICGC_labelDict = {'PRAD-CA': 22, 'LIRI-JP': 15, 'PACA-AU':20, 'PBCA-US':8, 'BRCA-KR':2, 'PACA-CA':20}

# GEO_metastatic & GEO_metastatic_primary
GEO_metastatic_labelDict = {'cervical':3, 'Gastric':25, 'kidney':11, 'Kidney':11, 'Liver':15, 'Breast':2, 'CRC':5, 
             'skin':24, 'esophagus':7, 'pancrease':20, 'Melanoma':31, 'Thyroid':27, 'ovarian':19}
GEO_metastatic_primary_labelDict = GEO_metastatic_labelDict

# GEO_primary
GEO_primary_labelDict = {'breast':2, 'Cervix':3, 'Prostate':22, 'ovary':19, 'thyroid':27, 'kidney':11, 'rectum':5, 'lung': 16, 'CRC':5}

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
 
# @torch.no_grad()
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

# @torch.no_grad()
def evaluate(model, data_loader, num, criterion, device):
    accurate = 0
    loss_sum = 0
    print("test: {}".format(num))
    model.eval()
    pred_label = []
    with torch.no_grad():
        for x_mRNA, y_label in data_loader:
            x_mRNA = x_mRNA.to(device)
            y_label = y_label.to(device)
            pred = model(x_mRNA)
            loss = criterion(pred, y_label)
            _, pred = torch.max(pred, 1)
            pred_label.extend(pred.tolist())
            accurate += sum(pred == y_label)
            loss_sum += loss.item()

    return loss_sum/num, accurate/num, pred_label

'''
def test_TCGA(path_test_data, path_weight, prediction_path, model, batch_size, device):
    test_data = pd.read_pickle(path_test_data)
    test_data = test_data.replace(np.nan, 0)

    x_test = test_data.iloc[:, :-1].values
    x_test = np.log2(x_test+1)
    x_test = x_test.reshape((x_test.shape[0], 1, x_test.shape[1]))

    y_test_0 = test_data.iloc[:,-1]
    y_test = [TCGA_labelDict[i] for i in y_test_0]

    test_data_set = MyDataSet(x_test, y_test)
    test_loader = torch.utils.data.DataLoader(test_data_set, batch_size=batch_size)

    model.load_state_dict(torch.load(path_weight))
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    test_loss, test_acc, pre_label = evaluate(model=model, data_loader=test_loader, num=len(test_data_set), criterion=criterion, device=device)

    Y_true = y_test 
    Y_true_label = test_data['label']
    Y_pre = pre_label
    print(Y_pre)
    Y_pre_label = [TolabelDict[i] for i in Y_pre]

    df = pd.DataFrame({'Y_true':Y_true, 'Y_true_label':Y_true_label, 'Y_pre':Y_pre, 'Y_pre_label':Y_pre_label})
    df.to_csv(prediction_path)
    mean_acc = cal_TCGA_acc(prediction_path)
    
    print('average precision_score', precision_score(Y_pre_label, Y_true_label, average='weighted', zero_division=0))
    print('average recall_score', recall_score(Y_pre_label, Y_true_label, average='weighted', zero_division=0))
    print('average f1_score', f1_score(Y_pre_label, Y_true_label, average='weighted'))
    print('average accuracy', mean_acc)
    return mean_acc
'''
    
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

def test_ICGC(path_test_data, path_weight, prediction_path, model, batch_size, device):
    test_data = pd.read_pickle(path_test_data)
    test_data = test_data.replace(np.nan, 0)

    x_test = test_data.iloc[:, :-1].values
    x_test = np.log2(x_test+1)
    x_test = x_test.reshape((x_test.shape[0], 1, x_test.shape[1]))

    y_test_0 = test_data.iloc[:,-1]
    y_test = [ICGC_labelDict[i] for i in y_test_0]

    test_data_set = MyDataSet(x_test, y_test)
    test_loader = torch.utils.data.DataLoader(test_data_set, batch_size=batch_size)
 
    model.load_state_dict(torch.load(path_weight))
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    test_loss, test_acc, pre_label = evaluate(model=model, data_loader=test_loader, num=len(test_data_set), criterion=criterion, device=device)

    Y_true = y_test 
    Y_true_label = test_data['label']

    Y_pre = pre_label
    Y_pre_label = [TolabelDict[i] for i in Y_pre]
    df = pd.DataFrame({'Y_true':Y_true, 'Y_true_label':Y_true_label, 'Y_pre':Y_pre, 'Y_pre_label':Y_pre_label})
    df.to_csv(prediction_path)

    print("The number of samples")
    print(Counter(test_data['label']))
    print('precision_score', precision_score(y_test, pre_label, average='weighted', zero_division=0))
    print('recall_score', recall_score(y_test, pre_label, average='weighted', zero_division=0))
    print('f1_score', f1_score(y_test, pre_label, average='weighted'))
    print('test_acc', test_acc.item())
    return round(test_acc.item(), 4)

def test_GEO_m(path_test_data, path_weight, prediction_path, model, batch_size, device):
    test_data = pd.read_pickle(path_test_data)
    test_data = test_data.replace(np.nan, 0)

    x_test = test_data.iloc[:, :-1].values
    x_test = np.log2(x_test+1)
    x_test = x_test.reshape((x_test.shape[0], 1, x_test.shape[1]))

    y_test_0 = test_data.iloc[:,-1]
    y_test = [GEO_metastatic_labelDict[i] for i in y_test_0]

    test_data_set = MyDataSet(x_test, y_test)
    test_loader = torch.utils.data.DataLoader(test_data_set, batch_size=batch_size)

    model.load_state_dict(torch.load(path_weight))
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    test_loss, test_acc, pre_label = evaluate(model=model, data_loader=test_loader, num=len(test_data_set), criterion=criterion, device=device)

    Y_true = y_test
    Y_true_label = test_data['label']

    Y_pre = pre_label
    Y_pre_label = [TolabelDict[i] for i in Y_pre]

    Y_pre_label_change = []
    find_label_list = ['COADREAD', 'BRCA', 'LIHC', 'PAAD', 'STAD', 'ESCA']
    find_label_dict = {'COADREAD':'CRC', 'BRCA':'Breast', 'LIHC':'Liver', 'PAAD': 'pancrease', 'STAD': 'Gastric', 'ESCA': 'Gastric'}
    for i in Y_pre_label:
        if i in find_label_list:
            i = find_label_dict[i]
        Y_pre_label_change.append(i)
    
    df = pd.DataFrame({'Y_true':Y_true, 'Y_true_label':Y_true_label, 'Y_pre':Y_pre, 'Y_pre_label':Y_pre_label})
    df.to_csv(prediction_path)
    mean_acc = cal_GEO_m_acc(prediction_path)

    print('precision_score', precision_score(Y_pre_label_change, Y_true_label, average='weighted', zero_division=0))
    print('recall_score', recall_score(Y_pre_label_change, Y_true_label, average='weighted', zero_division=0))
    print('f1_score', f1_score(Y_pre_label_change, Y_true_label,average='weighted'))
    print('average accuracy', mean_acc)
    return round(mean_acc, 4)

def cal_GEO_m_acc(prediction_path):
    predict_data = pd.read_csv(prediction_path)
    predict_num = predict_data.shape[0]
    correct_num = 0
    cancer_num = {'CRC': 0, 'Breast': 0, 'Liver': 0, 'pancrease': 0, 'Gastric': 0}
    cancer_num_correct = {'CRC': 0, 'Breast': 0, 'Liver': 0, 'pancrease': 0, 'Gastric': 0}

    multi_label = {'CRC': ['COADREAD'],'Breast': ['BRCA'],'Liver': ['LIHC'],'pancrease': ['PAAD'], 'Gastric': ['STAD', 'ESCA']}
    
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

def test_GEO_p_m(path_test_data, path_weight, prediction_path, model, batch_size, device):
    test_data = pd.read_pickle(path_test_data)
    test_data = test_data.replace(np.nan, 0)

    x_test = test_data.iloc[:, :-1].values
    x_test = np.log2(x_test+1)
    x_test = x_test.reshape((x_test.shape[0], 1, x_test.shape[1]))

    y_test_0 = test_data.iloc[:,-1]
    y_test = [GEO_metastatic_primary_labelDict[i] for i in y_test_0]

    test_data_set = MyDataSet(x_test, y_test)
    test_loader = torch.utils.data.DataLoader(test_data_set, batch_size=batch_size)
  
    model.load_state_dict(torch.load(path_weight))
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    test_loss, test_acc, pre_label = evaluate(model=model, data_loader=test_loader, num=len(test_data_set), criterion=criterion, device=device)

    Y_true = y_test
    Y_true_label = test_data['label']

    Y_pre = pre_label
    Y_pre_label = [TolabelDict[i] for i in Y_pre]

    Y_pre_label_change = []
    find_label_list = ['COADREAD', 'SKCM', 'UVM', 'KIRC', 'KIRP', 'KICH', 'CESC', 'OV']
    find_label_dict = {'COADREAD':'CRC', 'SKCM':'Melanoma', 'UVM':'Melanoma', 'KIRC':'kidney', 'KIRP':'kidney', 'KICH':'kidney', 'CESC':'cervical', 'OV':'ovarian'}

    for i in Y_pre_label:
        if i in find_label_list:
            i = find_label_dict[i]
        Y_pre_label_change.append(i)

    df = pd.DataFrame({'Y_true':Y_true, 'Y_true_label':Y_true_label, 'Y_pre':Y_pre, 'Y_pre_label':Y_pre_label})
    df.to_csv(prediction_path)
    mean_acc = cal_GEO_p_m_acc(prediction_path)

    print('precision_score', precision_score(Y_pre_label_change, Y_true_label, average='weighted', zero_division=0))
    print('recall_score', recall_score(Y_pre_label_change, Y_true_label, average='weighted', zero_division=0))
    print('f1_score', f1_score(Y_pre_label_change, Y_true_label, average='weighted'))
    print('average accuracy', mean_acc)
    return mean_acc

def cal_GEO_p_m_acc(predicition):
    predict_data = pd.read_csv(predicition)
    predict_num = predict_data.shape[0]
    correct_num = 0
    cancer_num = {'CRC': 0, 'Melanoma': 0, 'kidney': 0, 'cervical': 0, 'ovarian': 0}
    cancer_num_correct = {'CRC': 0, 'Melanoma': 0, 'kidney': 0, 'cervical': 0, 'ovarian': 0}

    multi_label = {'CRC': ['COADREAD'],'Melanoma': ['SKCM', 'UVM'],'kidney': ['KIRC', 'KIRP', 'KICH'],'cervical': ['CESC'], 'ovarian': ['OV']}
    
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
        per_cancer_acc[c]=round(cancer_num_correct[c]/cancer_num[c],4)
    print("The accuracy of each cancer")
    print(per_cancer_acc)
    return round(correct_num/predict_num, 4)

def test_GEO_p(path_test_data, path_weight, prediction_path, model, batch_size, device):
    test_data = pd.read_pickle(path_test_data)
    test_data = test_data.replace(np.nan, 0)

    x_test = test_data.iloc[:, :-1].values
    x_test = np.log2(x_test+1)
    x_test = x_test.reshape((x_test.shape[0], 1, x_test.shape[1]))

    y_test_0 = test_data.iloc[:,-1]
    y_test = [GEO_primary_labelDict[i] for i in y_test_0]

    test_data_set = MyDataSet(x_test, y_test)
    test_loader = torch.utils.data.DataLoader(test_data_set, batch_size=batch_size)
    
    model.load_state_dict(torch.load(path_weight))
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    test_loss, test_acc, pre_label = evaluate(model=model, data_loader=test_loader, num=len(test_data_set), criterion=criterion, device=device)

    Y_true = y_test
    Y_true_label = test_data['label']

    Y_pre = pre_label
    Y_pre_label = [TolabelDict[i] for i in Y_pre]

    Y_pre_label_change = []
    find_label_list = ['BRCA', 'CESC', 'PRAD', 'OV', 'THCA', 'KIRC', 'KIRP', 'KICH', 'LUAD', 'LUSC', 'COADREAD']
    find_label_dict = {'BRCA':'breast', 'CESC':'Cervix', 'PRAD':'Prostate', 'OV':'ovary', 'THCA': 'thyroid', 'KIRC':'kidney', 
                       'KIRP':'kidney', 'KICH':'kidney', 'LUAD':'lung', 'LUSC':'lung', 'COADREAD':'CRC'}

    for i in Y_pre_label:
        if i in find_label_list:
            i = find_label_dict[i]
        Y_pre_label_change.append(i)
    
    df = pd.DataFrame({'Y_true':Y_true, 'Y_true_label':Y_true_label, 'Y_pre':Y_pre, 'Y_pre_label':Y_pre_label})
    df.to_csv(prediction_path)
    mean_acc = cal_GEO_p_acc(prediction_path)

    print('precision_score', precision_score(Y_pre_label_change, Y_true_label, average='weighted', zero_division=0))
    print('recall_score', recall_score(Y_pre_label_change, Y_true_label, average='weighted', zero_division=0))
    print('f1_score', f1_score(Y_pre_label_change, Y_true_label,  average='weighted'))
    print('average accuracy', mean_acc)
    return mean_acc

def cal_GEO_p_acc(prediction_path):
    predict_data = pd.read_csv(prediction_path)
    predict_num = predict_data.shape[0]
    correct_num = 0
    cancer_num = {'breast': 0, 'Cervix': 0, 'Prostate': 0, 'ovary': 0, 'thyroid': 0, 
    'kidney': 0,  'lung': 0, 'CRC':0}
    cancer_num_correct = {'breast': 0, 'Cervix': 0, 'Prostate': 0, 'ovary': 0, 'thyroid': 0, 
    'kidney': 0, 'lung': 0, 'CRC':0}

    multi_label = {'breast': ['BRCA'], 'Cervix': ['CESC'], 'Prostate': ['PRAD'], 'ovary': ['OV'], 'thyroid': ['THCA'], 
    'kidney': ['KIRC', 'KIRP', 'KICH'], 'lung': ['LUAD', 'LUSC'], 'CRC':['COADREAD']}
    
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
    
    '''TCGA_labelDict = {'ACC': 0, 'BLCA': 1, 'BRCA': 2, 'CESC': 3, 'CHOL': 4, 'COADREAD': 5, 'DLBC': 6, 'ESCA': 7, 
                     'GBM': 8, 'HNSC': 9, 'KICH': 10, 'KIRC': 11, 'KIRP': 12, 'LAML': 13, 'LGG': 14, 'LIHC': 15, 
                     'LUAD': 16, 'LUSC': 17, 'MESO': 18, 'OV': 19, 'PAAD': 20, 'PCPG': 21, 'PRAD': 22, 'SARC': 23, 
                     'SKCM': 24, 'STAD': 25, 'TGCT': 26, 'THCA': 27, 'THYM': 28, 'UCEC': 29, 'UCS': 30, 'UVM': 31}'''
    TCGA_labelDict = { "BLCA":0, "BRCA": 1, "COAD": 2, "CRC": 3, "EAC": 4,"GC": 5, "HCC": 6, "LC": 7, "MB": 8, "NF": 9, "PCa": 10,
                        "PDAC": 11, "health":12}
    
    '''TEST_TO_TRAIN_MAPPING = {
        'BRCA': 'BRCA', 'COAD': 'COADREAD', 'CRC': 'COADREAD', 'EAC': 'ESCA',       
        'ESCC': 'ESCA', 'GC': 'STAD', 'HCC': 'LIHC', 'LC': 'LUAD',        
        'MB': 'GBM', 'PCa': 'PRAD', 'PDAC': 'PAAD', 'health': None,      
    }'''
    TEST_TO_TRAIN_MAPPING = {
        'BRCA': 'BRCA', 'COAD': 'COAD', 'CRC': 'COAD', 'EAC': 'ESCA',       
        'ESCC': 'ESCA', 'GC': 'STAD', 'HCC': 'HCC', 'LC': 'LUAD',        
        'MB': 'MB', 'PCa': 'PCa', 'PDAC': 'PAAD', 'health': "health"} 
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
        test_loss, test_acc, pre_label = evaluate(
            model=model, data_loader=test_loader, 
            num=len(test_data_set), criterion=criterion, device=device
        )
    
    print(f"测试损失: {test_loss:.6f}")
    print(f"测试准确率: {test_acc:.6f}")
    print(f"预测标签分布: {Counter(pre_label)}")
    print(f"预测的唯一类别数: {len(set(pre_label))}")
    
    # 保存结果
    Y_true = y_test  
    Y_true_mapped = y_test_mapped_labels  
    Y_true_original = y_test_original  
    Y_pre = pre_label  
    Y_pre_label = [TolabelDict.get(i, f"Unknown_{i}") for i in Y_pre]
    
    df = pd.DataFrame({
        'Y_true': Y_true,
        'Y_true_original_label': Y_true_original,  
        'Y_true_mapped_label': Y_true_mapped,      
        'Y_pre': Y_pre,
        'Y_pre_label': Y_pre_label                 
    })
    df.to_csv(prediction_path, index=True)
    
    mean_acc = cal_TCGA_acc_flexible(prediction_path)
    calculate_performance_by_original_labels(df)
    
    return mean_acc


# 3. 新的灵活的准确率计算函数
def cal_TCGA_acc_flexible(prediction_path):
    df = pd.read_csv(prediction_path, header=0, index_col=0)
    
    # 基于映射后的TCGA标签计算
    Y_true = df['Y_true_mapped_label']
    Y_pre = df['Y_pre_label']
    
    # 整体准确率
    correct = (Y_true == Y_pre).sum()
    total = len(Y_true)
    overall_acc = correct / total if total > 0 else 0
    
    print(f"\n整体准确率: {overall_acc:.4f} ({correct}/{total})")
    
    # 每个类别的准确率
    unique_labels = Y_true.unique()
    print("\n每个TCGA类别的准确率:")
    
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
            
            # 计算准确率
            correct = (df[mask]['Y_true_mapped_label'] == df[mask]['Y_pre_label']).sum()
            total = mask.sum()
            acc = correct / total
            
            print(f"{orig_label} -> {mapped_label}: {acc:.4f} ({correct}/{total})")
            
            # 显示该类别的预测分布
            pred_distribution = df[mask]['Y_pre_label'].value_counts()
            if len(pred_distribution) > 1:
                print(f"  预测分布: {pred_distribution.to_dict()}")
