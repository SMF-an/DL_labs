# Lab1--Multi-layer Perceptron

史沐凡
23307130075

## 1 Introduction

**Multi-layer Perceptron** is a neural network composed of fully connected layers, with at least one **hidden layer**, and the output of each hidden layer is transformed through an **activation function**. Key features:  
- Neurons in adjacent layers are fully connected (each neuron receives inputs from all neurons in the previous layer).  
- Hidden layers use non-linear activation functions (e.g., ReLU, sigmoid) to model complex patterns (enabling approximation of non-linear relationships).  
- Trained via backpropagation: adjusts weights/biases to minimize prediction error (e.g., cross-entropy for classification, MSE for regression).  
- Applications: Pattern recognition, image classification, regression tasks, natural language processing, and embedded system predictions (e.g., sensor data fusion in robotics).  

Simple yet powerful for handling structured data, forming the basis of deeper neural networks like CNNs and transformers.

### Why activation function is needed

If there were no nonlinear function, the neural network can still only be equivalent to a single-layer neural network with only an output layer, even if more hidden layers are added. The root of the problem lies in the fact that the fully connected layer merely performs **affine transformations** on the data. The superposition of multiple affine transformations still constitutes an affine transformation. The solution to the problem is to introduce **nonlinear transformations**.

Nonlinear functions are called **activation functions**. There are several common activation functions, such as **ReLU**, **Sigmoid** and **tanh**.

$$
ReLU(x) = max(x, 0)
$$

The graph of ReLU function
![ReLU](figs/activation/ReLU.png)

The graph of the derivative of ReLU function
![ReLU_d](figs/activation/ReLU_d.png)

$$
Sigmoid(x) = \frac{1}{1 + e^{-x}}
$$

The graph of Sigmoid function
![Sigmoid](figs/activation/Sigmoid.png)

The graph of the derivative of Sigmoid function
![Sigmoid_d](figs/activation/Sigmoid_d.png)

$$
tanh(x) = \frac{1 - e^{-2x}}{1 + e^{-2x}}
$$

The graph of tanh function
![tanh](figs/activation/tanh.png)

The graph of the derivative of tanh function
![tanh_d](figs/activation/tanh_d.png)

## 2 Experimental Setup

- Python
- Python virtual environment management tool(like anaconda, uv)
- PyTorch 
- CUDA(if there's a GPU on your device)

## 3 Experimental Procedure

### PART 1 -- Fitting the Sine Function

#### Program Pipeline

##### Get Data

```python
# Generate sample data
import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(-2 * np.pi, 2 * np.pi, 2000)
y = np.sin(x)

# Convert to PyTorch tensors
x_tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(1)
y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
```

##### Build a Network

```python
import torch
import torch.nn as nn
import torch.optim as optim

class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc3(out)
        return out
```

##### Initialize the Model

```python
# Initialize the model, loss function, and optimizer
input_size = 1
hidden_size = 100
output_size = 1
model = MLP(input_size, hidden_size, output_size)
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)
```

##### Train the Model

```python
# Train the model
num_epochs = 40000
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(x_tensor)
    loss = criterion(outputs, y_tensor)
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 100 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
```

##### Print the Results

```python
# Plot the results
model.eval()
predicted = model(x_tensor).detach().numpy()
plt.plot(x, y, label='Original')
plt.plot(x, predicted, label='Fitted')
plt.legend()
plt.show()
```

#### Hyperparameter Tuning Experiment

In order to enable the model to perform better and accelerate the convergence of loss in the training process, we can optimize the **hyperparameters** of training process and the model. We have set up comparative experiments for the following important parameters:
- the number of traning data
- the number of hidden layers
- the size of hidden layers
- the selection of activation function
- the epoches of training
- learning rate
- the size of mini-batch
- the selection of the loss function
- the seletion of optimizer

The initial configuration serves as our baseline of experiment.

| data | hidden layers | hidden size | activation | epoch | lr | batch size | loss | optimizer |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 2048 | 1 | 100 | ReLU | 2500 | 0.01 | =data | MSE | SGD |

The fitting result of the model
![baseline](figs/part1/baseline.png)

The training loss curve
![baseline_loss](figs/part1/baseline_loss.png)

The final training loss is 0.0287.

!!! 类型 We find a very interesting phenomena in the fitting result, that is, the model fits the middle part of sine function well, but fits bad on the side area of the function. Why our model behave like this?

    This is because the middle part is easier to learn for the model. The sine function in $ [-\frac{\pi}{2}, \frac{\pi}{2}] $ is just like a straight line, which is easy to fit for the network. In contrast, The side area of sine is fluctuant smooth curve, which needs more training to optimize. Thus, model chooses to fit the easy part at the beginning of the training, and fine tune the difficult part in the later stage.

##### Epoches of Training

With other conditions unchanged, we change the epoches of training to **20000**.

![epoch=20000](figs/part1/epoch=20000.png)

The final training loss is 0.0029. Obviously, the perfomance of the model is much better than the baseline, which is easy to understand. This configuration serves as baseline2, which will be used for comparison later.

Here is the result of **40000** epoches.

![epoch=40000](figs/part1/epoch=40000.png)

The final training loss is 0.0002. The model performs even better.

##### Batch Size

In initial configuration, we default use the whole batch to train an epoch. Here, we try to use the mini-batch of **256**.

![batch=256](figs/part1/batch=256.png)
![batch=256_loss](figs/part1/batch=256_loss.png)

The final training loss is 0.0135. We can observe that the training curve is more fluctuant than the baseline because of SGD.

##### Number of Hidden Layers

We change the number of hidden layers to **5** when epoch is 2500, which is insufficient for the training of a deep neural network. Here, we did this for observing some phenomena. 

![layer=5](figs/part1/layer=5.png)

The final training loss is 0.0282. In comparison with the baseline, this model fits the middle part very well and has a more smooth curve. All this is own to the powerful nonlinear expression ability of deep network. 

When epoch is 20000, we try a **2**-hidden-layers version.

![layer=2](figs/part1/layer=2.png)

The final training loss is 0.0002. The result is better than the one with only 1 hidden layer, which proves the strength of dnn.

##### Size of Hidden Layers

When epoch is 20000, we change the size of hidden layers to **10**, which is a small number.

![size=10](figs/part1/size=10.png)

The final training loss is 0.0728. From this graph, we can see that the fitted curve is connected by simple straight lines. We conclude the reason below.

ReLU is a piece-wise linear function. If we count the number of the straight lines of the fitted curve, we can find the number is right 10! Each neuron corresponds to a "linear segment" (the output changes linearly when the input falls within its valid range; otherwise, the output is 0). So the nonlinear expression of the entire network is composed of the weighted combination of these 10 "segmented linear activation blocks". Due to the scarcity of neurons, the fitting effect is very poor. This reminds us that if we want a good fitting effect, we need a greater quantity of neurons.

Then, we try a **200**-size version.

![size=200](figs/part1/size=200.png)

The final training loss is 0.0040. We can find that the fitting effect is instead worse than the baseline2. Why?

Because when the number of neurons in the hidden layer increases, the number of parameters in the model will increase significantly, which makes the optimization landscape of the loss function more complex. When the number of training rounds is fixed at 20000, the model with 200 neurons may not have converged to a better combination of parameters. So, the network with a larger scale needs more training rounds to converge to the optimal solution. 

But with the same epoch, deep network seems to perform better than broad network. There is a reason for this. Deep network can learn increasingly abstract feature representations through multiple layers of nonlinear transformations, which is difficult for the broad network with only 1 hidden layer. This reminds us that <u>it's better to choose deep network rather than broad network</u>.

##### Learning Rate

When epoch is 20000, we change the learning rate to **0.02**.

![lr=0.02](figs/part1/lr=0.02.png)
![lr=0.02_loss](figs/part1/lr=0.02_loss.png)

The final training loss is 0.0016. A greater learning rate indeed results in faster convergence.

During the experiment process, we have a finding: when the learning rate is greater than 0.12, the loss will become **nan** (not a number) and the training process couldn't go on. This happens because the ReLU activation function may lead to gradient explosion when the learning rate is too high. 

!!! 类型 Gradient Explosion
    **Gradient explosion** is a critical issue in training deep neural networks, occurring when gradients of the loss function grow exponentially large during backpropagation. This leads to excessively large weight updates, causing the model’s parameters to oscillate wildly or diverge (e.g., outputs becoming NaN/inf).   

To solve this problem, we clip the gradient to below 1.0, which means all gradients greater than 1 will be clipped to 1.
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

After applying gradient clipping, training process could go on even though the learning rate is very high. Here is the result of "learning rate = **0.4**, epoch = 2500".

![lr=0.4](figs/part1/lr=0.4.png)
![lr=0.4_loss](figs/part1/lr=0.4_loss.png)

We can see that the loss curve performs continuous and intense fluctuations in the later stage of training and the fitting result is also bad. This is because when the step size is too large, the model parameters will oscillate back and forth within the "optimal solution region", unable to converge stably to a definite parameter combination. So the learning rate can not be too large. 

But too small learning rate results in too slow convergence, which needs more training rounds. In conclusion, 0.01 is an appropriate value.

##### Number of Training Data

When epoch is 20000, we change the number of traning data to **128**.

![data=128](figs/part1/data=128.png)

The final training loss is 0.0034. We can see that the performance of model doesn't degrade seriously. It is related to the characteristics of our current task. The sine function has the strong regularity. Even if only a small number of samples are collected, these samples can still contain the core characteristics of the function (peaks, troughs, zeros, and trend changes). The model can generalize to the entire domain by learning these features.

And then, we test what will happen if data sampling is uneven. In experiment, seven-eighths of the data is in $ [-2\pi, 0] $, and the remaining one eighth is in $ (0, 2\pi] $. (The total amount of data is still 2048.) 

![uneven_data](figs/part1/uneven_data.png)

We can see that the fitting effect of right part is obviously worse than the left part, which caused by uneven data sampling. 

##### Activation Function

###### Sigmoid 

When epoch is 20000, we change the activation function to **Sigmoid**.

![Sigmoid](figs/part1/Sigmoid.png)

The final training loss is 0.0696. The shape of fitting curve is more smooth, which aligns with the characteristic of Sigmoid. And we seem to find that the fitting effect is worse than the baseline2, especiallly in the side area. This is because of gradient vanishing.

!!! 类型 Gradient vanishing
    **Gradient vanishing** is a problem in deep networks where loss gradients shrink to near zero as they propagate backward, making deep layers hard to train. It’s mainly caused by saturating activations (e.g., sigmoid) with tiny derivatives, leading to slow convergence and poor feature learning in deep layers.

Non-ReLU activation (such as Sigmoid, Tanh) has a "saturation zone". When the absolute value of input x is relatively large (e.g., $ 2\pi $ ), the derivative will approach 0, resulting in "gradient vanishing". So the "motivation" for parameter updates is significantly weakened, causing the training to converge extremely slowly.

To solve this problem, we introduce BatchNorm. 

!!! 类型 BatchNorm
    **Batch Normalization** (BN) is a layer in deep learning that normalizes input features within a batch by adjusting their mean and variance. It reduces internal covariate shift, accelerates convergence, mitigates gradient vanishing, and enables more stable training of deep networks. Typically placed after linear layers and before activation functions, BN is widely used to improve the robustness and efficiency of neural network training.

The `nn.BatchNorm1d` adjusts the input of each batch to a distribution with "mean ≈ 0 and variance ≈ 1", avoiding the situation where extremely large or small input values cause non-ReLU activations to enter the saturation zone, thereby alleviating the problem of gradient vanishing.

![Sigmoid_norm](figs/part1/Sigmoid_norm.png)

The final training loss is 0.0365. The result is better than before.

When epoch is 20000, we try a **tanh** version.

![tanh](figs/part1/tanh.png)

The final training loss is 0.0063. We can see that the result of tanh is better than Sigmoid. I have summarized the following reasons:
1. The output range of tanh is \([-1, 1]\), which is exactly the same as the range of values of the sine function. It can directly cover the positive and negative intervals of the target function through the output of the hidden layer. However, the output of Sigmoid is always \((0, 1)\), and it requires the "positive-negative combination" of the weights in the output layer to generate negative values, which increases the learning difficulty.
2. The maximum value of tanh's derivative is 1; the maximum value of Sigmoid's derivative is only 0.25. Tanh can retain stronger gradients during backpropagation, alleviating the problem of gradient vanishing and enabling more efficient parameter updates.

##### Loss Function

###### Mean Squared Error Loss -- `nn.MSELoss`

$$
L = \frac{1}{N} \sum_{i=1}^{N} (y_{pred,i} - y_{true,i})^2
$$

The MSE loss is more sensitive to large errors (as the errors are squared and thus amplified), capable of penalizing significant deviations and has the excellent mathematical properties (continuously differentiable), which makes it convenient for gradient descent optimization.

###### Mean Absolute Error Loss -- `nn.L1Loss`

$$
L = \frac{1}{N} \sum_{i=1}^{N} | y_{pred,i} - y_{true,i} |
$$

It is less sensitive to **outliers** (predictions that deviate significantly from the true values) than MSE because it calculates the absolute error rather than the squared error, and thus is more robust. However, its drawback is that the derivative is discontinuous at zero error, which may affect the convergence speed.

![L1](figs/part1/L1.png)

###### Smooth L1 Loss -- `nn.SmoothL1Loss()`

$$
L =
\begin{cases}
0.5 |x|^2, |x| \le 1 \\
|x| - 0.5, |x| > 1 
\end{cases} \\
x = y_{pred} - y_{true}
$$

Combining the advantages of MSE and L1: Using MSE (smooth and with continuous derivatives) when the error is small (close to 0), and using L1 (avoiding the excessive penalty of MSE for large errors), the convergence is more stable.

![SL1](figs/part1/SL1.png)

##### Optimizer

###### SGD (Stochastic Gradient Descent)

Unlike "Batch Gradient Descent (BGD)" which calculates the average gradient for all samples, SGD randomly selects one sample (or a small batch of samples, known as "Mini-batch SGD") to calculate the gradient, and then updates the model parameters based on the gradient. This randomness reduces the computational cost, and the introduced noise may help the model escape from local optima.

```python
optimizer = optim.SGD(model.parameters(), lr=learning_rate)
```

###### Adam

Combining the advantages of momentum and adaptive learning rates (such as RMSprop), it can automatically adjust the learning rate for each parameter, has a fast convergence speed, and is less sensitive to hyperparameters (such as the learning rate), making it one of the most commonly used optimizers at present.

```python
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
```

When the epoch is 2500, we change the optimizer to Adam.

![Adam](figs/part1/Adam.png)
![Adam_loss](figs/part1/Adam_loss.png)

The final training loss is 0.0001. We can see that the convergence speed is very fast.

###### SGD + Momentum

Adding the momentum mechanism to the basic SGD to simulate the "inertia" in physics, it can accelerate convergence (especially in the valley-shaped loss function) and reduce oscillations.

```python
optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
```

![SGDM](figs/part1/SGDM.png)
![SGDM_loss](figs/part1/SGDM_loss.png)

The final training loss is 0.0037. Although the convergence speed is slower than Adam, but better than SGD.

#### Result

After many experiments, we determine the final configuration.

| data | hidden layers | hidden size | activation | epoch | lr | batch size | loss | optimizer |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 2048 | 2 | 100 | ReLU | 2500 | 0.01 | =data | MSE | Adam |

The fitting result of the model
![baseline](figs/part1/baseline.png)

The training loss curve
![baseline_loss](figs/part1/baseline_loss.png)

The final training loss is 0.0001, which is very low. And it has less computational cost.

### PART 2 -- Regression and Classification

To enable machines to observe what is round and what is square, distinguish various colors and shapes, and then classify or predict certain things based on these features. In fact, this is a **regression** problem.

In Classification task, we usually use the cross-entropy as the loss function. 

**Cross-Entropy** (CE) is a fundamental measure of discrepancy between two probability distributions (e.g., the true class distribution and a model’s predicted distribution). For two discrete probability distributions \( P \) (true distribution) and \( Q \) (predicted distribution) over a set of outcomes, cross-entropy is defined as: 
$$ 
H(P, Q) = -\sum_{x} P(x) \log Q(x) 
$$
- \( P(x) \): Probability of true outcome \( x \) (e.g., 1 for the correct class, 0 otherwise in classification).  
- \( Q(x) \): Model’s predicted probability of outcome \( x \).  

Smaller values mean \( Q \) is more aligned with \( P \).  

Next, we will introduce an instance of logistic regression on the Titanic dataset. Before formally starting working, it's better to get an understanding of the nature of the dataset.

!!! 类型 Titanic dataset

    The Titanic dataset is a classic benchmark dataset in machine learning, widely used for introductory classification tasks (e.g., predicting survival). Below is a concise overview:

    ##### 1. Source & Background  
    Derived from real passenger records of the RMS Titanic, which sank in 1912 after hitting an iceberg. The dataset includes historical demographic, travel, and survival data.

    ##### 2. Data Scale  
    - **Training set**: ~891 samples (with survival labels).  
    - **Test set**: ~418 samples (without survival labels, for prediction submissions).  

    ##### 3. Key Variables  
    | Variable | Meaning |
    |:-:|:-|
    | `Survived` | Target variable (0 = Did not survive; 1 = Survived) |
    | `Pclass` | Ticket class (1 = 1st class, 2 = 2nd class, 3 = 3rd class; proxy for socioeconomic status) |
    | `Sex` | Gender (male/female; a strong predictor of survival) |
    | `Age` | Age (in years; has missing values) |
    | `SibSp` | Number of siblings/spouses aboard |
    | `Parch` | Number of parents/children aboard |
    | `Ticket` | Ticket number (rarely used for prediction) |
    | `Fare` | Passenger fare (correlated with `Pclass`) |
    | `Cabin` | Cabin number (has many missing values) |
    | `Embarked` | Port of embarkation (C = Cherbourg; Q = Queenstown; S = Southampton) |

    ##### 4. Core Characteristics  
    - **Missing values**: Common in `Age` (≈20% missing), `Cabin` (≈77% missing), and `Embarked` (few missing).  
    - **Survival bias**: Women, children, and 1st-class passengers had higher survival rates (reflecting historical "women and children first" protocols).  

#### Program Pipeline

##### Read Data

```python
# 读取Titanic数据集
import pandas as pd
dataset = pd.read_csv('titanic.csv')

# 数据预处理
features = dataset[['Pclass', 'Age', 'SibSp', 'Parch', 'Fare']]
label = dataset['Survived']

# 处理缺失值
features['Age'].fillna(features['Age'].median(), inplace=True)

# 转换成Tensor
x_tensor = torch.FloatTensor(features.values)
y_tensor = torch.LongTensor(label.values)
```

We replace the missing values with the median of the non-missing `Age` values.

In this implementation, we use 5 features of data -- `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`. `Pclass` and `Fare` reflect the socioeconomic status. `SibSp` and `Parch` reflect the family structure and social relationships of the passengers, such as whether they are traveling alone or the size of their families. They are significantly correlated with the survival probability. For example, passengers with relatives might assist each other during the rescue operation. `Age` is chosen because the children are more likely to be rescued.

##### Build a Network

```python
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
        out = self.fc3(out)
        out = self.sigmoid(out)
        return out
```

##### Train the Model

```python
# 初始化模型、损失函数和优化器
model = LogisticRegressionModel(5, 10)
criterion = nn.BCELoss()
optimizer = optim.SGD(model.parameters(), lr=0.001)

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
```

In this task, the loss function is **BCELoss** (Binary Cross-Entropy Loss), which is often used for binary classification tasks (outputs are 0 or 1). It measures the discrepancy between the model’s predicted probabilities (mapped to [0,1] via a `sigmoid` activation) and the true binary labels (0 = negative class, 1 = positive class). For each sample, given predicted probability \( p \) and true label \( y \) (0 or 1), the loss is:
$$  
\text{BCELoss} = -[y \cdot \log(p) + (1-y) \cdot \log(1-p)] 
$$     

##### Result

![baseline](figs/part2/baseline.png)

#### Our Advancement

We conduct some improvements to curent model:
- Add a new feature -- `Sex` (according to historical "women and children first" protocols)
- Merge the two features -- `SibSp` and `Parch` into one features -- `FamilySize`(`FamilySize` = `SibSp` + `Parch` + 1) to strengthen the depiction of family structure
- Increase the number of hidden layers to 2
- Increase the size of hidden layers to 50
- Switch to the Adam optimizer

![my_model](figs/part2/my_model.png)

The loss drops to below 0.4 and the accuracy rises above 0.8.

### PART 3 -- Fashion-MNIST

The **MNIST** (Modified National Institute of Standards and Technology) dataset is a classic benchmark for handwritten digit classification. It consists of 70,000 grayscale images (60,000 training + 10,000 testing) of handwritten digits (0-9), each sized 28x28 pixels with a single channel. 

**Fashion-MNIST** is a popular benchmark dataset for image classification, designed as a more realistic alternative to MNIST. It consists of 70,000 grayscale images (60,000 training + 10,000 testing) of 10 fashion categories (e.g., T-shirts, trousers, shoes, bags), each sized 28x28 pixels with a single channel.  

| Label | Description |
|:-:|:-:|
| 0 | T-shirt |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle Boot |

![dataset](figs/part3/dataset.png)

#### Program Pipeline

##### Read Data

```python
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor()
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor()
)

train_dataloader = DataLoader(training_data, batch_size=64)
test_dataloader = DataLoader(test_data, batch_size=64)
```

##### Build a Network

```python
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNetwork()
```

##### Train the Model

```python
learning_rate = 5e-3
batch_size = 64
epochs = 100

loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

def train_loop(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        # Compute prediction and loss
        optimizer.zero_grad()
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()


        if batch % 100 == 0:
            loss, current = loss.item(), batch * batch_size + len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")
```

The `nn.CrossEntropyLoss()` function performs the softmax operation, so we don't need to add a softmax layer in the network.

`model.train()` sets the model to training mode -- important for batch normalization and dropout layers.

##### Test the model

```python
def test_loop(dataloader, model, loss_fn):
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0

    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")

for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train_loop(train_dataloader, model, loss_fn, optimizer)
    test_loop(test_dataloader, model, loss_fn)
print("Done!")
```

`model.eval()` sets the model to evaluation mode -- important for batch normalization and dropout layers.

Evaluating the model with `torch.no_grad()` ensures that no gradients are computed during test mode also serves to reduce unnecessary gradient computations and memory usage for tensors with `requires_grad=True`.

##### Result

![baseline](figs/part3/baseline.png)

#### Our Advancement

##### Dropout

**Dropout** is a regularization technique for neural networks to prevent overfitting. During training, it randomly deactivates a fraction of neurons (and their connections) with a specified probability (e.g., 0.5), forcing the network to learn robust, redundant features instead of relying on specific neurons. 

In testing, all neurons are active, and weights are scaled by the keep probability (1 - dropout rate) or adjusted via inverted dropout during training. By reducing co-adaptation between neurons, dropout improves model generalization to unseen data, widely used in deep networks like MLPs and CNNs.

##### Learning Rate Scheduling

`torch.optim.lr_scheduler.LRScheduler` provides several methods to adjust the learning rate based on the number of epochs. `torch.optim.lr_scheduler.ReduceLROnPlateau` allows dynamic learning rate reducing based on some validation measurements.

Learning rate scheduling should be applied after optimizer’s update.

```python
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.2)

for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train_loop(train_dataloader, model, loss_fn, optimizer)
    test_loop(test_dataloader, model, loss_fn)
    scheduler.step()
```

In the code, `step_size` is the interval of learning rate decay -- the learning rate will be reduced once every 10 epochs of training; `gamma` is the learning rate decay factor -- each time there is a decay, the new learning rate = the old learning rate × gamma.

![my_model](figs/part3/my_model.png)

## 4 Conclusion

In this lab, we trained and evaluated simple feedforward networks after standard preprocessing (normalization and basic encoding), finding that proper data handling and modest regularization were necessary for stable training and better generalization. Key observations: learning rate and batch size strongly influenced convergence speed and final accuracy, while increasing model capacity without stronger regularization led to clear overfitting on validation data. For next steps, apply targeted data augmentation for image tasks, experiment with deeper or convolutional architectures, and run systematic hyperparameter searches (e.g., grid or Bayesian optimization) to improve robustness.