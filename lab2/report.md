## Lab2 -- House Prices Prediction

史沐凡
23307130075

### 1 Introduction

**Kaggle** is a leading online platform for data science and machine learning. It hosts global competitions where participants solve real-world problems (e.g., image classification, predictive analytics) to win prizes.  

**"House Prices - Advanced Regression Techniques"** is a widely used "playground" competition for honing data science and regression skills. Its core task is to predict the final sale prices of residential properties in Ames, Iowa (USA), using the Ames Housing Dataset. The data includes ~1,460 training samples and ~1,459 test samples, each described by 79 explanatory variables (e.g., house size, bedroom count, neighborhood, quality ratings) spanning nominal, ordinal, discrete, and continuous types.  

### 2 Experimental Setup

- Python
- Python virtual environment management tool(like anaconda, uv)
- PyTorch 
- CUDA(if there's a GPU on your device)

### 3 Experimental Procedure

#### Base Implementation

##### Load and Process Data

```python
# Load data
train_data = pd.read_csv('data/train.csv')
test_data = pd.read_csv('data/test.csv')

# Preprocess data
def preprocess_data(data):
    data = data.select_dtypes(include=[np.number]).interpolate().dropna()
    return data

train_data = preprocess_data(train_data)
test_data = preprocess_data(test_data)

X = train_data.drop(['Id', 'SalePrice'], axis=1)
X_test = test_data.drop('Id', axis=1)
y = train_data['SalePrice']

# Standardize data
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_test = scaler.transform(X_test)

# Convert to PyTorch tensors
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y.values, dtype=torch.float32).view(-1, 1)
X_test = torch.tensor(X_test, dtype=torch.float32)
```

I will explain some of the code below.

```python
data = data.select_dtypes(include=[np.number]).interpolate().dropna()
```

This line of code is a common operation for data cleaning in Pandas. `select_dtypes(include=[np.number])` filters all numerical type columns (int, float, etc.) in the data, and automatically exclude non-numerical columns (string, date, categorical columns, etc.). `interpolate()` interpolates and fills the filtered numeric columns (default is linear interpolation). It is more reasonable than directly using `fillna(0)` or `fillna(mean)`: filling based on the trend of valid data before and after the missing values, which is suitable for time series and ordered data. `dropna()` deletes the rows that still have missing values after interpolation, because interpolation cannot handle the situation where "all values at the beginning or end of the column are missing" (with no reference data before or after). So after these operations, we obtain a complete set of pure numerical data without any missing values.

```python
X = train_data.drop(['Id', 'SalePrice'], axis=1)
```

This line of code removes the irrelevant identifier column (`Id`) and the target variable column (`SalePrice`) from the training data.

```python
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_test = scaler.transform(X_test)
```

This line of code represents the core process of feature standardization (Z-score standardization), which aims to convert numerical features into a standard normal distribution format with "mean = 0 and variance = 1", addressing the issue of "scale differences" among different features. `fit_transform` learns data distribution and transform the training set; `transform` uses the $ \mu $ and $ \sigma $ learned directly from the training set to transform the test set, without recalculating the distribution of the test set (to avoid data leakage).

!!! 类型 Why do we need to standardize?
    Many machine learning algorithms are sensitive to "feature scales". If not standardized, the model will default to the assumption that "features with larger scales are more important". This leads to model bias, slow convergence and even inaccurate predictions. After standardization, the scales of all features are unified (mean 0, variance 1), enabling the model to treat each feature equally, thereby improving training efficiency and prediction accuracy.

##### Build a Network

```python
# Define the model
class HousePriceModel(nn.Module):
    def __init__(self, input_dim):
        super(HousePriceModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

input_dim = X.shape[1]

# Define loss function
criterion = nn.MSELoss()
```

##### K-fold Cross-validation

**K-fold cross-validation** (K-CV) is a common machine learning evaluation method to assess a model’s generalization ability.  

###### Core Steps:
1. Split the training dataset into K equal (or nearly equal) subsets called "folds".  
2. For each fold: Use K-1 folds as the training set to fit the model, and the remaining 1 fold as the validation set to test performance.  
3. Repeat K times (each fold acts as the validation set once), then average the K validation metrics (e.g., MSE, accuracy) as the final model performance.  

###### Key Purpose:
- Maximize data utilization (no waste of training data compared to a single train-validation split).  
- Reduce the impact of random data splitting on evaluation results, leading to more robust and reliable model assessments.  

###### Typical K Value:
K=5 or K=10 is widely used (balances computational efficiency and evaluation accuracy).

```python
# K-Fold Cross Validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)
fold = 1
for train_index, val_index in kf.split(X):
    X_train, X_val = X[train_index], X[val_index]
    y_train, y_val = y[train_index], y[val_index]

    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    model = HousePriceModel(input_dim)
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    
    # Train the model
    epochs = 100
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
        
    model.eval()
    outputs = model(X_train)
    loss = criterion(outputs, y_train) / len(y_train)
    val_outputs = model(X_val)
    val_loss = criterion(val_outputs, y_val) / len(y_val)
    
    print(f'Fold {fold}, Train loss: {loss.item():.4f}, Val loss: {val_loss.item():.4f}')
    fold += 1
```

##### Retrain the Model Using the Complete Training Dataset and Make Predictions

```python
train_dataset = TensorDataset(X, y)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
print(len(train_loader))
# Train the model
model = HousePriceModel(input_dim)
optimizer = optim.Adam(model.parameters(), lr=0.005)
epochs = 100
for epoch in range(epochs):
    model.train()
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
    
    if (epoch + 1) % 10 == 0:
        model.eval()
        outputs = model(X)
        loss = criterion(outputs, y) / len(y)
        print(f'Epoch {epoch + 1}, Loss: {loss.item():.4f}')

# Make predictions on the test set
model.eval()
predictions = model(X_test).detach().numpy()

# Save predictions
submission = pd.DataFrame({'Id': test_data['Id'], 'SalePrice': predictions.flatten()})
submission.to_csv('submission.csv', index=False)
```

##### Result

We submit our prediction to the Kaggle webpage and get the score of **0.16293**.

#### Our Advancement

##### Overfitting

We notice that the amount of data is relatively small (only about 1,460 training samples) to the neural networks, which may lead to serious **overfitting**. To handle this, we add the **dropout** to the network.

```python
class HousePriceModel(nn.Module):
    def __init__(self, input_dim):
        super(HousePriceModel, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
    
    def forward(self, x):
        output = self.fc(x)
        return output
```

The score rises to **0.15761**, which proves our improvement works.

##### Loss Function

In the base implementation, we use the MSE as our loss function. But let's consider the characteristics of housing price data. The distribution of house prices is severely skewed to the right (the majority of houses are of medium and low prices, while a few luxury houses have extremely high prices). The original MSE heavily penalizes extreme values (high-priced houses), causing the model to overly focus on fitting the high-priced houses and neglecting the prediction accuracy of medium and low-priced houses. We pay more attention to the relative error rather than the absolute error.

So we switch to **RMSLE**(Root-Mean-Squared-Logarithmic-Error), same as the evalution method in Kaggle. Taking logs means that errors in predicting expensive houses and cheap houses will affect the result equally.

$$
\text{RMSLE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (\log(y_i + \epsilon) - \log(\hat{y_i} + \epsilon))^2}
$$

```python
class RMSLELoss(nn.Module):
    def __init__(self, epsilon=1e-8):
        super().__init__()
        self.epsilon = epsilon
        self.mse = nn.MSELoss()
    
    def forward(self, outputs, targets):
        # 确保输出为正
        outputs = torch.clamp(outputs, min=0)
        
        log_outputs = torch.log(outputs + self.epsilon)
        log_targets = torch.log(targets + self.epsilon)
        
        return torch.sqrt(self.mse(log_outputs, log_targets))
```

##### Feature Engineering

There are a lot of **non-numeric** features in the training data. But in our base implementation, we actually didn't use them! So it's not surprising that it doesn't get a satisfactory score.

Non-numeric types of features cannot be directly input into neural networks. The solution is to encode non-numeric features into numeric format. The non-numeric features are mainly categorical features. In this lab, we just handle them.

Categorical features are mainly divided into two categories -- ordinal features and nominal features. 

**Ordinal features** have a clear sequential relationship. For example, the feature `ExterQual` (the quality of the material on the exterior) has 5 categories -- Ex (Excellent), Gd (Good), TA (Average/Typical), Fa (Fair), Po (Poor). We directly map the categories to consecutive integers. In this example, we map [Po, Fa, TA, Gd, Ex] to [0, 1, 2, 3, 4].

```python
def encode_ordinal_features(data, le_dict=None, is_train=True):
    """编码序数型特征：LabelEncoder（手动指定顺序）"""
    data = data.copy()
    if is_train:
        le_dict = {}
        for col in ORDINAL_FEATURES:
            if col in data.columns:
                le = LabelEncoder()
                # 手动指定类别顺序（确保编码后顺序与等级一致）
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
```

**Nominal features** don't have a sequential relationship. For example, the feature `MSZoning` (the general zoning classification of the sale) has 8 categories -- A (Agriculture), C (Commercial), FV (Floating Village Residential), I (Industrial), RH (Residential High Density), RL (Residential Low Density), RP (Residential Low Density Park), RM (Residential Medium Density). We convert each category into a binary column (0 = not belonging, 1 = belonging). That is, **one-hot** encoding.

However, if some features have a lot of categories (`Neighborhood` has 25 communities), the feature dimensions will be too many. So the aforementioned method is only suitable for low-card features (the number of categories < 10). For the high-card features, we use the embedding layer of the neural network to map categories to low-dimensional dense vectors (for example, 25 categories → 10-dimensional vectors). The embedded vectors can be learned through training to represent the semantic relationships between categories (for example, the vectors of "high-end communities" are close to each other).

```python
def encode_nominal_features(data, ohe_cols=None, high_card_maps=None, is_train=True):
    """编码名义型特征：低基数独热，高基数索引"""
    data = data.copy()
    if is_train:
        # 低基数：独热编码（drop_first避免多重共线性）
        ohe_data = pd.get_dummies(data[LOW_CARD_NOMINAL], prefix=LOW_CARD_NOMINAL, drop_first=True)
        ohe_cols = ohe_data.columns.tolist()
        
        # 高基数：创建类别→索引映射（0开始）
        high_card_maps = {}
        for col in HIGH_CARD_NOMINAL:
            if col in data.columns:
                cats = data[col].unique().tolist()
                high_card_maps[col] = {cat: idx for idx, cat in enumerate(cats)}
                data[col] = data[col].map(high_card_maps[col])
        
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
                ohe_data[col] = 0
        ohe_data = ohe_data[ohe_cols]
        
        # 高基数特征：用训练集映射，未见过的类别映射为0
        for col in HIGH_CARD_NOMINAL:
            if col in data.columns and col in high_card_maps:
                data[col] = data[col].map(lambda x: high_card_maps[col].get(x, 0))
        
        # 合并并删除原始列
        data = pd.concat([data, ohe_data], axis=1)
        data = data.drop(LOW_CARD_NOMINAL, axis=1)
        return data
```

The policy for handling missing values of non-numeric features is: filling with 'NA' for the ordinal features, fillling with the mode for the nominal features.

#### Future Vision

We can try some other models to solve this probblem, such as xgboost, lightgbm and so on. After that, we can merge the prediction results of diverse models to get a better score.

### 4 Conclusion

We implemented a neural-network pipeline for the Ames house-price task that included numeric preprocessing, K-fold cross-validation, and careful handling of categorical features (one‑hot encoding, embeddings, and ordinal mapping). Adding dropout and switching to RMSLE improved generalization and the Kaggle score (best submission ≈ 0.1576); next steps are richer feature engineering and model ensembling (e.g., XGBoost, LightGBM).