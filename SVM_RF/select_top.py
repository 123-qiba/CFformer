import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def select_methydeep_features(data_path, save_path='./'):
    """
    按照MethylDeep论文方法选择30个最重要的甲基化位点
    
    Parameters:
    -----------
    data_path : str
        原始数据路径（包含所有特征）
    save_path : str
        保存筛选后数据的路径
    
    Returns:
    --------
    top30_features : list
        选出的30个特征列名
    """
    
    # 1. 加载数据
    print("="*60)
    print("MethylDeep 特征选择流程")
    print("="*60)
    
    data = pd.read_pickle(data_path).replace(np.nan, 0)
    print(f"原始数据形状: {data.shape}")
    print(f"原始特征数: {data.shape[1]-1}")
    
    # 分离特征和标签
    feature_cols = data.columns[:-1].tolist()
    X = data[feature_cols].values
    y = data.iloc[:, -1].values
    
    # 标签编码
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    cancer_types = le.classes_
    n_types = len(cancer_types)
    print(f"癌症类型数: {n_types}")
    print(f"类别: {cancer_types}")
    
    # 2. 第一步：两两差异甲基化分析
    # 由于我们没有完整的ChAMP pipeline，这里用ANOVA F-value近似
    # 更严格的做法应该用limma或ChAMP，但这里提供一个简化版本
    from sklearn.feature_selection import f_classif
    
    print("\n第一步：计算每个位点与癌症类型的相关性...")
    f_scores, p_values = f_classif(X, y_encoded)
    
    # 3. 模拟“频率”计算
    # 真实做法需要两两组间比较，这里用F-value的排名来近似
    # 如果你有足够的计算资源，应该用真正的两两比较
    print("第二步：构建位点重要性排序...")
    
    # 为了模拟频率≥45，我们选择F-value最高的前2000个位点
    # 因为频率高的位点通常也是与分类最相关的位点
    f_rank = np.argsort(f_scores)[::-1]  # 降序
    top_n = min(2000, len(feature_cols))
    high_freq_indices = f_rank[:top_n]
    high_freq_features = [feature_cols[i] for i in high_freq_indices]
    print(f"选择F-value最高的 {top_n} 个位点作为高频候选")
    
    # 4. 第三步：随机森林重要性排序
    print("第三步：随机森林重要性排序...")
    X_high = X[:, high_freq_indices]
    
    # 训练随机森林获取特征重要性
    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_high, y_encoded)
    
    # 获取重要性排序
    importance = rf.feature_importances_
    top30_indices_in_high = np.argsort(importance)[::-1][:30]
    top30_indices = [high_freq_indices[i] for i in top30_indices_in_high]
    top30_features = [feature_cols[i] for i in top30_indices]
    
    print(f"\n选出的30个特征:")
    for i, feat in enumerate(top30_features):
        print(f"  {i+1:2d}. {feat}")
    
    # 5. 保存筛选后的数据
    data_selected = data[top30_features + [data.columns[-1]]]
    
    # 保存为pkl
    output_path = f"{save_path}methydeep_data_30_test_features.pkl"
    data_selected.to_pickle(output_path)
    print(f"\n筛选后的数据已保存到: {output_path}")
    print(f"新数据形状: {data_selected.shape}")
    
    # 保存特征列表
    with open(f"{save_path}methydeep_top30_test_features.txt", 'w') as f:
        for feat in top30_features:
            f.write(f"{feat}\n")
    
    return top30_features

if __name__ == "__main__":
    # 使用示例
    data_path = '../tol_data/test.pkl' # 请修改为您的数据路径
    #data_path = '../tol_data/TCGA.pkl'  # 如果需要测试 TCGA 数据，请修改为对应路径
    # data_path = '../tol_data/rna.pkl'  # 如果需要测试 RNA 数据，请修改为对应路径
    selected_features = select_methydeep_features(data_path)