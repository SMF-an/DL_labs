import torch

import torch.nn as nn
import torch.optim as optim

# 定义模型
class LogisticRegressionModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LogisticRegressionModel, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc3(out)
        out = self.sigmoid(out)
        return out

# 读取Titanic数据集
import pandas as pd
dataset = pd.read_csv('DL_note/lab1/data/titanic.csv')

# 数据预处理
features = dataset[['Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'Sex']]
label = dataset['Survived']

# 处理缺失值
features['Age'] = features['Age'].fillna(features['Age'].median())
features['Sex'] = features['Sex'].map({'male': 0, 'female': 1})
features['FamilySize'] = features['SibSp'] + features['Parch'] + 1
features = features.drop(['SibSp', 'Parch'], axis=1)

# 转换成Tensor
x_tensor = torch.FloatTensor(features.values)
y_tensor = torch.LongTensor(label.values)

# 初始化模型、损失函数和优化器
model = LogisticRegressionModel(5, 50)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练模型
num_epochs = 1000
losses = []
accuracies = []
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(x_tensor)
    loss = criterion(outputs, y_tensor.float().unsqueeze(1))
    loss.backward()
    optimizer.step()

    losses.append(loss.item())

    model.eval()
    predicted = model(x_tensor)
    predicted = torch.round(predicted).detach().numpy().squeeze()
    accuracy = (predicted == y_tensor.numpy()).mean()
    accuracies.append(accuracy)

import matplotlib.pyplot as plt
plt.plot(losses, label='Loss')
plt.plot(accuracies, label='Accuracy')
plt.legend()
plt.show()
