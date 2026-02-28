import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import os  # 新增：处理路径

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

# 新增：路径配置（避免硬编码）
DATA_DIR = os.path.join('DL_note', 'lab2', 'data')
OUTPUT_DIR = os.path.join('DL_note', 'lab2')
os.makedirs(OUTPUT_DIR, exist_ok=True)  # 确保输出目录存在


# -------------------------- 数据预处理工具函数 --------------------------
def fill_missing_values(data, mode_dict=None, is_train=True):
    """改进：使用字典保存众数，替代全局变量"""
    data = data.copy()
    if is_train:
        mode_dict = {}  # 用字典存储每个分类特征的众数
    
    # 数值型特征：插值填充（对年份类特征特殊处理）
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        # 年份类特征用中位数填充（避免插值产生不合理年份）
        if 'Yr' in col or 'Year' in col:
            data[col] = data[col].fillna(data[col].median()).astype(int)
        else:
            data[col] = data[col].interpolate(method='linear').fillna(data[col].median()).astype(float)
    
    # 分类型特征：填充策略
    cat_cols = data.select_dtypes(exclude=[np.number]).columns
    for col in cat_cols:
        if col in ORDINAL_FEATURES:
            # 序数特征缺失值填充为'NA'
            data[col] = data[col].fillna('NA')
        else:
            # 其他分类特征：用训练集众数填充
            if is_train:
                mode_val = data[col].mode()[0] if not data[col].mode().empty else 'None'
                data[col] = data[col].fillna(mode_val)
                mode_dict[col] = mode_val  # 存入字典
            else:
                data[col] = data[col].fillna(mode_dict.get(col, 'None'))
    
    if is_train:
        return data, mode_dict
    else:
        # 测试集不需要返回 mode_dict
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
                # 处理训练集中可能出现的未在预设列表中的类别（映射为'NA'）
                data[col] = data[col].apply(lambda x: x if x in le.classes_ else 'NA')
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
        
        # 高基数：创建类别→索引映射（0开始），增加'Unknown'类别处理未知值
        high_card_maps = {}
        for col in HIGH_CARD_NOMINAL:
            if col in data.columns:
                cats = data[col].unique().tolist()
                # 预留未知类别位置（索引0），原有类别索引+1
                high_card_maps[col] = {cat: idx+1 for idx, cat in enumerate(cats)}
                high_card_maps[col]['Unknown'] = 0  # 未知类别映射为0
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
        
        # 高基数特征：用训练集映射，未见过的类别映射为'Unknown'（索引0）
        for col in HIGH_CARD_NOMINAL:
            if col in data.columns and col in high_card_maps:
                data[col] = data[col].map(lambda x: high_card_maps[col].get(x, 0)).astype(int)
        
        # 合并并删除原始列
        data = pd.concat([data, ohe_data], axis=1)
        data = data.drop(LOW_CARD_NOMINAL, axis=1)
        return data


def preprocess_data(train_data, test_data):
    """完整预处理流程：填充缺失值→编码→合并→标准化"""
    # --- 插入到 preprocess_data 函数最开始 ---
    # 1. 剔除离群值 (仅针对训练集)
    if 'SalePrice' in train_data.columns:
        # 官方推荐剔除 GrLivArea > 4000 的样本
        train_data = train_data.drop(train_data[(train_data['GrLivArea'] > 4000) & (train_data['SalePrice'] < 300000)].index)

    # 2. 构造 TotalSF (最强特征)
    for df in [train_data, test_data]:
        df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
        # 还可以添加更多交互特征
        df['HasPool'] = df['PoolArea'].apply(lambda x: 1 if x > 0 else 0)
        df['Has2ndFloor'] = df['2ndFlrSF'].apply(lambda x: 1 if x > 0 else 0)

    # 3. 处理输入特征的偏度 (Skewness)
    from scipy.stats import skew
    numeric_feats = train_data.select_dtypes(include=[np.number]).columns
    
    # 修复：排除目标变量 SalePrice
    if 'SalePrice' in numeric_feats:
        numeric_feats = numeric_feats.drop('SalePrice')
    
    # 计算偏度
    skewed_feats = train_data[numeric_feats].apply(lambda x: skew(x.dropna()))
    skewed_feats = skewed_feats[skewed_feats > 0.75]
    skewed_feats = skewed_feats.index
    
    # 对偏度高的特征做 log1p 变换
    train_data[skewed_feats] = np.log1p(train_data[skewed_feats])
    test_data[skewed_feats] = np.log1p(test_data[skewed_feats])

    # 1. 填充缺失值（使用字典保存众数）
    train_data, mode_dict = fill_missing_values(train_data, is_train=True)
    test_data = fill_missing_values(test_data, mode_dict=mode_dict, is_train=False)

    # 2. 编码序数型特征
    train_data, le_dict = encode_ordinal_features(train_data, is_train=True)
    test_data = encode_ordinal_features(test_data, le_dict=le_dict, is_train=False)
    
    # 3. 编码名义型特征
    train_data, ohe_cols, high_card_maps = encode_nominal_features(train_data, is_train=True)
    test_data = encode_nominal_features(test_data, ohe_cols=ohe_cols, high_card_maps=high_card_maps, is_train=False)
    
    # 4. 分离特征和目标变量（训练集），对房价做对数变换（改善分布）
    X_train = train_data.drop(['Id', 'SalePrice'], axis=1)
    y_train = np.log1p(train_data['SalePrice'])  # 对数变换，还原时用expm1
    X_test = test_data.drop('Id', axis=1)
    
    # 5. 分离数值特征和独热特征（标准化仅应用于非独热特征）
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
    # 分离高基数特征索引（供嵌入层使用）
    high_card_indices_train = torch.tensor(
        X_train[HIGH_CARD_NOMINAL].values.astype(np.int64), 
        dtype=torch.long
    ) if HIGH_CARD_NOMINAL and all(col in X_train.columns for col in HIGH_CARD_NOMINAL) else None

    high_card_indices_test = torch.tensor(
        X_test[HIGH_CARD_NOMINAL].values.astype(np.int64), 
        dtype=torch.long
    ) if HIGH_CARD_NOMINAL and all(col in X_test.columns for col in HIGH_CARD_NOMINAL) else None
    
    X_train_tensor = torch.tensor(X_train_combined, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
    X_test_tensor = torch.tensor(X_test_combined, dtype=torch.float32)
    
    return (X_train_tensor, y_train_tensor, high_card_indices_train), (X_test_tensor, high_card_indices_test), scaler, high_card_maps


# -------------------------- 改进的神经网络模型（支持嵌入层） --------------------------
class HousePriceModel(nn.Module):
    def __init__(self, input_dim, high_card_maps):
        super(HousePriceModel, self).__init__()
        # 高基数特征嵌入层配置（动态计算嵌入维度）
        self.embeddings = nn.ModuleList()
        self.embedding_dims = []  # 记录每个嵌入层的维度
        for col in HIGH_CARD_NOMINAL:
            if col in high_card_maps:
                num_categories = len(high_card_maps[col])
                # 动态计算嵌入维度：min(50, 类别数//2)，避免维度过高
                emb_dim = min(50, num_categories // 2) if num_categories > 2 else 1
                self.embeddings.append(nn.Embedding(num_categories, emb_dim))
                self.embedding_dims.append(emb_dim)
        
        # 全连接层输入维度 = 原始特征维度 + 所有嵌入向量维度
        total_embedding_dim = sum(self.embedding_dims)
        self.fc_input_dim = input_dim + total_embedding_dim
        
        # 改进：加入批归一化和更合理的网络结构
        self.fc = nn.Sequential(
            nn.Linear(self.fc_input_dim, 512),
            nn.BatchNorm1d(512),  # 批归一化加速收敛
            nn.ReLU(),
            nn.Dropout(0.2),  # 提高 dropout 比例增强泛化
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1)  
        )
    
    def forward(self, x, high_card_indices=None):
        # 嵌入层前向传播
        embeddings = []
        if high_card_indices is not None and len(self.embeddings) > 0:
            for i, emb_layer in enumerate(self.embeddings):
                idx = high_card_indices[:, i].unsqueeze(1)  # [batch_size, 1]
                emb = emb_layer(idx).squeeze(1)  # [batch_size, embedding_dims]
                embeddings.append(emb)
        
        # 合并原始特征和嵌入特征
        if embeddings:
            x = torch.cat([x] + embeddings, dim=1)
        
        return self.fc(x)


# -------------------------- 早停机制（新增）--------------------------
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_model = None

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_model = model.state_dict()
        elif val_loss > self.best_loss + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.best_model = model.state_dict()
            self.counter = 0


# -------------------------- 主流程 --------------------------
if __name__ == "__main__":
    # 1. 加载数据（使用配置的路径）
    train_path = os.path.join(DATA_DIR, 'train.csv')
    test_path = os.path.join(DATA_DIR, 'test.csv')
    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)
    
    # 2. 完整预处理
    (X_train, y_train, high_card_train), (X_test, high_card_test), scaler, high_card_maps = preprocess_data(train_data, test_data)
    
    # 3. 定义模型参数
    input_dim = X_train.shape[1]
    criterion = nn.MSELoss()  # 基于对数房价的MSE
    
    # 4. K折交叉验证（改进评估指标）
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_scores = []  # 保存各折的验证分数
    
    for fold, (train_index, val_index) in enumerate(kf.split(X_train), 1):
        # 拆分训练/验证集
        X_train_fold, X_val_fold = X_train[train_index], X_train[val_index]
        y_train_fold, y_val_fold = y_train[train_index], y_train[val_index]
        high_card_train_fold = high_card_train[train_index] if high_card_train is not None else None
        high_card_val_fold = high_card_train[val_index] if high_card_train is not None else None
        
        # 创建DataLoader
        train_dataset = TensorDataset(X_train_fold, y_train_fold, high_card_train_fold) if high_card_train_fold is not None else TensorDataset(X_train_fold, y_train_fold)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        
        # 初始化模型、优化器和早停
        fold_model = HousePriceModel(input_dim, high_card_maps)
        optimizer = optim.Adam(fold_model.parameters(), lr=0.001, weight_decay=1e-5)  # 调整权重衰减
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)  # 更积极的学习率调整
        early_stopping = EarlyStopping(patience=30, min_delta=1e-5)
        
        # 训练
        epochs = 300
        for epoch in range(epochs):
            fold_model.train()
            train_loss = 0.0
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
                train_loss += loss.item() * batch_X.size(0)  # 累计损失
            
            # 验证
            fold_model.eval()
            with torch.no_grad():
                val_outputs = fold_model(X_val_fold, high_card_val_fold) if high_card_val_fold is not None else fold_model(X_val_fold)
                val_loss = criterion(val_outputs, y_val_fold)
            
            # 学习率调度
            scheduler.step(val_loss)
            # 早停检查
            early_stopping(val_loss, fold_model)
            if early_stopping.early_stop:
                print(f"Fold {fold} 早停于第 {epoch+1} 轮")
                break
        
        # 加载最佳模型
        fold_model.load_state_dict(early_stopping.best_model)
        
        # 计算评估指标（转换回原始房价尺度）
        with torch.no_grad():
            y_train_pred = np.expm1(fold_model(X_train_fold, high_card_train_fold).numpy())
            y_val_pred = np.expm1(fold_model(X_val_fold, high_card_val_fold).numpy())
            y_train_true = np.expm1(y_train_fold.numpy())
            y_val_true = np.expm1(y_val_fold.numpy())
            
            train_rmse = np.sqrt(mean_squared_error(y_train_true, y_train_pred))
            val_rmse = np.sqrt(mean_squared_error(y_val_true, y_val_pred))
            train_r2 = r2_score(y_train_true, y_train_pred)
            val_r2 = r2_score(y_val_true, y_val_pred)
        
        fold_scores.append(val_rmse)
        print(f'Fold {fold}:')
        print(f'  训练 RMSE: {train_rmse:.2f}, R²: {train_r2:.4f}')
        print(f'  验证 RMSE: {val_rmse:.2f}, R²: {val_r2:.4f}\n')
    
    # 打印交叉验证结果
    print(f'5折交叉验证平均验证RMSE: {np.mean(fold_scores):.2f} ± {np.std(fold_scores):.2f}')
    
    # 5. 全量训练最终模型
    full_dataset = TensorDataset(X_train, y_train, high_card_train) if high_card_train is not None else TensorDataset(X_train, y_train)
    full_loader = DataLoader(full_dataset, batch_size=32, shuffle=True)
    final_model = HousePriceModel(input_dim, high_card_maps)
    optimizer = optim.Adam(final_model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    early_stopping = EarlyStopping(patience=30)
    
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
            total_loss += loss.item() * batch_X.size(0)
        
        # 计算平均损失
        avg_loss = total_loss / len(full_dataset)
        # 学习率调度
        scheduler.step(avg_loss)
        # 早停检查
        early_stopping(avg_loss, final_model)
        if early_stopping.early_stop:
            print(f"全量训练早停于第 {epoch+1} 轮")
            break
        
        # 每20轮打印损失
        if (epoch + 1) % 20 == 0:
            print(f'Epoch {epoch + 1}, 平均损失: {avg_loss:.6f}')
    
    # 加载最佳模型
    final_model.load_state_dict(early_stopping.best_model)
    # 保存模型权重（新增）
    torch.save(final_model.state_dict(), os.path.join(OUTPUT_DIR, 'house_price_model.pth'))
    
    # 6. 测试集预测（转换回原始房价尺度）
    final_model.eval()
    with torch.no_grad():
        predictions_log = final_model(X_test, high_card_test) if high_card_test is not None else final_model(X_test)
        predictions = np.expm1(predictions_log.detach().numpy().flatten())  # 还原对数变换
    
    # 7. 保存结果
    submission = pd.DataFrame({'Id': test_data['Id'], 'SalePrice': predictions})
    submission_path = os.path.join(OUTPUT_DIR, 'submission_with_cat_encoding.csv')
    submission.to_csv(submission_path, index=False)
    print(f"预测结果已保存到 {submission_path}")