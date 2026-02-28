import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# -------------------------- 全局配置（特征分类）--------------------------
# 1. 序数型特征（有明确顺序：Ex>Gd>TA>Fa>Po>NA）
ORDINAL_FEATURES = [
    'ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'HeatingQC', 'KitchenQual',
    'Functional', 'FireplaceQu', 'GarageQual', 'GarageCond', 'PoolQC'
]
# 序数特征的等级顺序（NA视为最低等级）
ORDINAL_ORDER = np.array(['NA', 'Po', 'Fa', 'TA', 'Gd', 'Ex']) 
# 特殊处理BsmtExposure的顺序
EXPOSURE_ORDER = np.array(['NA', 'No', 'Mn', 'Av', 'Gd']) 
# 特殊处理Functional的顺序
FUNCTION_ORDER = np.array(['NA', 'Sal', 'Sev', 'Maj2', 'Maj1', 'Mod', 'Min2', 'Min1', 'Typ'])

# 2. 低基数名义型特征（类别数<10，适合独热编码）
LOW_CARD_NOMINAL = [
    'MSZoning', 'Street', 'Alley', 'LotShape', 'LandContour', 'Utilities',
    'LotConfig', 'LandSlope', 'Condition1', 'Condition2', 'BldgType', 'HouseStyle',
    'RoofStyle', 'RoofMatl', 'MasVnrType', 'Foundation', 'MiscFeature',
    'BsmtFinType1', 'BsmtFinType2', 'Heating', 'CentralAir', 'Electrical',
    'GarageType', 'GarageFinish', 'PavedDrive', 'SaleType', 'SaleCondition', 'Fence'
]

# 3. 高基数名义型特征（类别数≥10，适合索引编码+嵌入层）
HIGH_CARD_NOMINAL = ['Neighborhood', 'Exterior1st', 'Exterior2nd']

# -------------------------- 数据预处理工具函数 --------------------------
def fill_missing_values(data, is_train=True):
    """填充缺失值：数值型插值，分类型众数/NA填充"""
    data = data.copy()
    
    # 数值型特征：插值填充
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    data[numeric_cols] = data[numeric_cols].interpolate(method='linear').fillna(data[numeric_cols].median()).astype(float)
    
    # 分类型特征：填充策略
    cat_cols = data.select_dtypes(exclude=[np.number]).columns
    for col in cat_cols:
        if col in ORDINAL_FEATURES:
            # 序数特征缺失值填充为'NA'
            data[col] = data[col].fillna('NA')
        else:
            # 其他分类特征：用训练集众数填充（测试集复用训练集众数）
            if is_train:
                mode_val = data[col].mode()[0] if not data[col].mode().empty else 'None'
                data[col] = data[col].fillna(mode_val)
                # 保存众数供测试集使用
                globals()[f'{col}_mode'] = mode_val
            else:
                data[col] = data[col].fillna(globals().get(f'{col}_mode', 'None'))
    return data

def encode_ordinal_features(data, le_dict=None, is_train=True):
    """编码序数型特征：LabelEncoder（手动指定顺序）"""
    data = data.copy()
    if is_train:
        le_dict = {}
        for col in ORDINAL_FEATURES:
            if col in data.columns:
                le = LabelEncoder()
                # 手动指定类别顺序（确保编码后顺序与等级一致）
                if col == 'BsmtExposure':
                    le.classes_ = EXPOSURE_ORDER
                elif col == 'Functional':
                    le.classes_ = FUNCTION_ORDER
                else:
                    le.classes_ = ORDINAL_ORDER
                data[col] = le.transform(data[col])
                le_dict[col] = le
        return data, le_dict
    else:
        # 测试集：复用训练集的LabelEncoder
        for col in ORDINAL_FEATURES:
            if col in data.columns and col in le_dict:
                # 处理测试集出现的训练集未见过的类别（映射为'NA'的编码）
                unknown_mask = ~data[col].isin(le_dict[col].classes_)
                data.loc[unknown_mask, col] = 'NA'
                data[col] = le_dict[col].transform(data[col])
        return data

def encode_nominal_features(data, ohe_cols=None, high_card_maps=None, is_train=True):
    """编码名义型特征：低基数独热，高基数索引"""
    data = data.copy()
    if is_train:
        # 低基数：独热编码（drop_first避免多重共线性）
        ohe_data = pd.get_dummies(data[LOW_CARD_NOMINAL], prefix=LOW_CARD_NOMINAL, drop_first=True).astype(float)
        ohe_cols = ohe_data.columns.tolist()
        
        # 高基数：创建类别→索引映射（0开始）
        high_card_maps = {}
        for col in HIGH_CARD_NOMINAL:
            if col in data.columns:
                cats = data[col].unique().tolist()
                high_card_maps[col] = {cat: idx for idx, cat in enumerate(cats)}
                data[col] = data[col].map(high_card_maps[col]).astype(int)
        
        # 合并独热编码结果
        data = pd.concat([data, ohe_data], axis=1)
        # 删除原始名义特征列（已编码）
        data = data.drop(LOW_CARD_NOMINAL, axis=1)
        return data, ohe_cols, high_card_maps
    else:
        # 测试集：复用训练集的编码规则
        ohe_data = pd.get_dummies(data[LOW_CARD_NOMINAL], prefix=LOW_CARD_NOMINAL, drop_first=True)
        # 确保测试集独热列与训练集一致（缺失列补0）
        for col in ohe_cols:
            if col not in ohe_data.columns:
                ohe_data[col] = 0.0
        ohe_data = ohe_data[ohe_cols].astype(float)
        
        # 高基数特征：用训练集映射，未见过的类别映射为0
        for col in HIGH_CARD_NOMINAL:
            if col in data.columns and col in high_card_maps:
                data[col] = data[col].map(lambda x: high_card_maps[col].get(x, 0)).astype(int)
        
        # 合并并删除原始列
        data = pd.concat([data, ohe_data], axis=1)
        data = data.drop(LOW_CARD_NOMINAL, axis=1)
        return data

def preprocess_data(train_data, test_data):
    """完整预处理流程：填充缺失值→编码→合并→标准化"""
    # 1. 填充缺失值
    train_data = fill_missing_values(train_data, is_train=True)
    test_data = fill_missing_values(test_data, is_train=False)
    
    # 2. 编码序数型特征
    train_data, le_dict = encode_ordinal_features(train_data, is_train=True)
    test_data = encode_ordinal_features(test_data, le_dict=le_dict, is_train=False)
    
    # 3. 编码名义型特征
    train_data, ohe_cols, high_card_maps = encode_nominal_features(train_data, is_train=True)
    test_data = encode_nominal_features(test_data, ohe_cols=ohe_cols, high_card_maps=high_card_maps, is_train=False)
    
    # 4. 分离特征和目标变量（训练集）
    X_train = train_data.drop(['Id', 'SalePrice'], axis=1)
    y_train = train_data['SalePrice']
    X_test = test_data.drop('Id', axis=1)
    
    # 5. 分离数值特征（含编码后的序数/高基数特征）和独热特征（无需标准化）
    # 标准化仅应用于非独热特征（数值型+序数型+高基数索引）
    non_ohe_cols = [col for col in X_train.columns if col not in ohe_cols]
    ohe_cols_train = [col for col in ohe_cols if col in X_train.columns]
    
    # 标准化
    scaler = StandardScaler()
    X_train_non_ohe = scaler.fit_transform(X_train[non_ohe_cols])
    X_test_non_ohe = scaler.transform(X_test[non_ohe_cols])
    
    # 合并标准化后的特征和独热特征
    X_train_combined = np.hstack([X_train_non_ohe, X_train[ohe_cols_train].values])
    X_test_combined = np.hstack([X_test_non_ohe, X_test[ohe_cols_train].values])
    
    # 6. 转换为PyTorch张量
    # 分离高基数特征索引（供嵌入层使用）和其他特征（数值+序数+独热）
    if HIGH_CARD_NOMINAL and HIGH_CARD_NOMINAL[0] in X_train.columns:
        high_card_indices_train = torch.tensor(
            X_train[HIGH_CARD_NOMINAL].values.astype(np.int64), 
            dtype=torch.long  # 嵌入层需要long类型索引
        )
    else:
        high_card_indices_train = None

    if HIGH_CARD_NOMINAL and HIGH_CARD_NOMINAL[0] in X_test.columns:
        high_card_indices_test = torch.tensor(
            X_test[HIGH_CARD_NOMINAL].values.astype(np.int64), 
            dtype=torch.long
        )
    else:
        high_card_indices_test = None
    
    X_train_tensor = torch.tensor(X_train_combined, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
    X_test_tensor = torch.tensor(X_test_combined, dtype=torch.float32)
    
    # 返回结果：特征张量 + 高基数特征索引（供嵌入） + scaler（后续部署）
    return (X_train_tensor, y_train_tensor, high_card_indices_train), (X_test_tensor, high_card_indices_test), scaler, high_card_maps

# -------------------------- 改进的神经网络模型（支持嵌入层） --------------------------
class HousePriceModel(nn.Module):
    def __init__(self, input_dim, high_card_maps):
        super(HousePriceModel, self).__init__()
        # 高基数特征嵌入层配置（每个高基数特征一个嵌入层）
        self.embeddings = nn.ModuleList()
        self.embedding_dims = 5  # 嵌入向量维度（可调参）
        for col in HIGH_CARD_NOMINAL:
            if col in high_card_maps:
                num_categories = len(high_card_maps[col])
                self.embeddings.append(nn.Embedding(num_categories, self.embedding_dims))
        
        # 全连接层输入维度 = 原始特征维度 + 所有嵌入向量维度
        total_embedding_dim = len(self.embeddings) * self.embedding_dims
        self.fc_input_dim = input_dim + total_embedding_dim
        
        # 全连接层
        self.fc = nn.Sequential(
            nn.Linear(self.fc_input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),  # 防止过拟合
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 1)  
        )
    
    def forward(self, x, high_card_indices=None):
        # 嵌入层前向传播：每个高基数特征的索引→嵌入向量
        embeddings = []
        if high_card_indices is not None and len(self.embeddings) > 0:
            for i, emb_layer in enumerate(self.embeddings):
                # high_card_indices: [batch_size, num_high_card_features]
                idx = high_card_indices[:, i].unsqueeze(1)  # [batch_size, 1]
                emb = emb_layer(idx).squeeze(1)  # [batch_size, embedding_dims]
                embeddings.append(emb)
        
        # 合并原始特征和嵌入特征
        if embeddings:
            x = torch.cat([x] + embeddings, dim=1)
        
        # 全连接层传播
        return self.fc(x)

# -------------------------- 主流程 --------------------------
if __name__ == "__main__":
    # 1. 加载数据
    train_data = pd.read_csv('DL_note/lab2/data/train.csv')
    test_data = pd.read_csv('DL_note/lab2/data/test.csv')
    
    # 2. 完整预处理（含非数值特征编码）
    (X_train, y_train, high_card_train), (X_test, high_card_test), scaler, high_card_maps = preprocess_data(train_data, test_data)
    
    # 3. 定义模型参数
    input_dim = X_train.shape[1]  # 非嵌入部分的特征维度
    model = HousePriceModel(input_dim, high_card_maps)
    criterion = nn.MSELoss()
    
    # 4. K折交叉验证
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold = 1
    for train_index, val_index in kf.split(X_train):
        # 拆分训练/验证集
        X_train_fold, X_val_fold = X_train[train_index], X_train[val_index]
        y_train_fold, y_val_fold = y_train[train_index], y_train[val_index]
        high_card_train_fold = high_card_train[train_index] if high_card_train is not None else None
        high_card_val_fold = high_card_train[val_index] if high_card_train is not None else None
        
        # 创建DataLoader
        if high_card_train_fold is not None:
            # 数据集包含：特征 + 标签 + 高基数索引
            train_dataset = TensorDataset(X_train_fold, y_train_fold, high_card_train_fold)
        else:
            train_dataset = TensorDataset(X_train_fold, y_train_fold)

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        
        # 初始化模型和优化器
        fold_model = HousePriceModel(input_dim, high_card_maps)
        optimizer = optim.Adam(fold_model.parameters(), lr=0.001)  # 降低学习率防止过拟合
        
        # 训练
        epochs = 100
        fold_model.train()
        for epoch in range(epochs):
            for batch in train_loader:
                if high_card_train_fold is not None:
                    batch_X, batch_y, batch_high_card = batch
                else:
                    batch_X, batch_y = batch
                    batch_high_card = None
                
                optimizer.zero_grad()
                outputs = fold_model(batch_X, batch_high_card) if batch_high_card is not None else fold_model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
        
        # 验证
        fold_model.eval()
        with torch.no_grad():
            train_outputs = fold_model(X_train_fold, high_card_train_fold) if high_card_train_fold is not None else fold_model(X_train_fold)
            train_loss = criterion(train_outputs, y_train_fold) / len(y_train_fold)
            
            val_outputs = fold_model(X_val_fold, high_card_val_fold) if high_card_val_fold is not None else fold_model(X_val_fold)
            val_loss = criterion(val_outputs, y_val_fold) / len(y_val_fold)
        
        print(f'Fold {fold}, Train loss: {train_loss.item():.4f}, Val loss: {val_loss.item():.4f}')
        fold += 1
    
    # 5. 全量训练最终模型
    if high_card_train is not None:
        full_dataset = TensorDataset(X_train, y_train, high_card_train)
    else:
        full_dataset = TensorDataset(X_train, y_train)
    full_loader = DataLoader(full_dataset, batch_size=16, shuffle=True)
    final_model = HousePriceModel(input_dim, high_card_maps)
    optimizer = optim.Adam(final_model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)
    epochs = 200
    
    for epoch in range(epochs):
        final_model.train()
        total_loss = 0.0
        for batch in full_loader:
            if high_card_train is not None:
                batch_X, batch_y, batch_high_card = batch
            else:
                batch_X, batch_y = batch
                batch_high_card = None
                
            optimizer.zero_grad()
            outputs = final_model(batch_X, batch_high_card) if batch_high_card is not None else final_model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        # 每10轮打印损失
        if (epoch + 1) % 10 == 0:
            final_model.eval()
            with torch.no_grad():
                full_outputs = final_model(X_train, high_card_train) if high_card_train is not None else final_model(X_train)
                avg_loss = criterion(full_outputs, y_train) / len(y_train)
            print(f'Epoch {epoch + 1}, Avg Loss: {avg_loss.item():.4f}')
    
    # 6. 测试集预测
    final_model.eval()
    with torch.no_grad():
        predictions = final_model(X_test, high_card_test) if high_card_test is not None else final_model(X_test)
        predictions = predictions.detach().numpy().flatten()
    
    # 7. 保存结果
    submission = pd.DataFrame({'Id': test_data['Id'], 'SalePrice': predictions})
    submission.to_csv('DL_note/lab2/submission_with_cat_encoding.csv', index=False)
    print("预测结果已保存到 submission_with_cat_encoding.csv")