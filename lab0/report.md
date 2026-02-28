## Lab0--Introduction to PyTorch

史沐凡
23307130075

### 1 Introduction

**PyTorch** is an open-source machine learning library that offers a flexible dynamic computational graph and a rich set of APIs, enabling deep learning researchers and developers to easily implement complex neural network models.

In this lab, we will learn how to build a deep learning model using PyTorch, including loading and preprocessing data, constructing a neural network and training and evaluating the model.

### 2 Experimental Setup

- Python
- Python virtual environment management tool(like anaconda, uv)
- PyTorch 
- CUDA(if there's a GPU on your device)
- Jupyter Notebook

### 3 Experimental Procedure

#### Tensor

**Tensor** is the core data structure in PyTorch. Tensors are very similar to arrays and matrices. In PyTorch, we use tensors to encode the inputs and outputs of the model, as well as the parameters of the model. Tensors can be run on a GPU or other hardware accelerators and have been optimized for automatic differentiation.

##### Initialize a Tensor

Tensors can be initialized in four ways: 

1. Created directly from the data
```python
data = [[1, 2],[4, 4]]
x_data = torch.tensor(data)
```

2. Created from NumPy arrays
```python
np_array = np.array(data)
x_np = torch.from_numpy(np_array)
```

3. Created from another tensor
```python
x_ones = torch.ones_like(x_data) # retains the properties of x_data
```

The new tensor retains the properties (shape and data type) of the parameter tensor, unless explicitly overridden.
```python
x_rand = torch.rand_like(x_data, dtype=torch.float) # overrides the datatype of x_data
```

4. Create using random values or constant values
```python
shape = (2,3)
rand_tensor = torch.rand(shape)
ones_tensor = torch.ones(shape)
zeros_tensor = torch.zeros(shape)
```
"Shape" is a tuple representing the dimensions of a tensor.

##### Properties of Tensor

For this tensor, 
```python
tensor = torch.rand(3,4)
```

Its shape is 
```plaintext
torch.Size([3, 4])
```

Its datatype is
```plaintext
torch.float32
```

And its device tensor is stored on 
```plaintext
cpu
```

##### Operations on Tensors

###### Indexing and Slicing(like NumPy)

- The index is compiled starting from 0.
- Negative index indicates that the index is compiled in reverse order.
- The colon : is used for slicing: `start:stop:step`

For this instance, 
```python
tensor = torch.ones(4, 4)
```

`tensor[0]` represents for the first row of the tensor
```plaintext
tensor([1., 1., 1., 1.])
```

`tensor[:, 0]` represents for the first column of the tensor
```plaintext
tensor([1., 1., 1., 1.])
```

`tensor[..., -1]` represents for the last column of the tensor
```plaintext
tensor([1., 1., 1., 1.])
```

###### Concatenate Tensors

We can use `torch.cat` to concatenate a sequence of tensors along the specified dimension. `dim=0` means concatenation by rows, `dim=1` means concatenation by columns.

```python
t1 = torch.cat([tensor, tensor, tensor], dim=1)
```

```plaintext
tensor([[1., 0., 1., 1., 1., 0., 1., 1., 1., 0., 1., 1.],
        [1., 0., 1., 1., 1., 0., 1., 1., 1., 0., 1., 1.],
        [1., 0., 1., 1., 1., 0., 1., 1., 1., 0., 1., 1.],
        [1., 0., 1., 1., 1., 0., 1., 1., 1., 0., 1., 1.]])
```

###### Arithmetic Operations

Tensor supports operations of addition(+), subtraction(-), multiplication(*), division(/), exponentiation(**), dot product and matrix multiplication.

The dot product between matrices is a **element-wise** product. It can be carried out in the following several ways.

```python
z1 = tensor * tensor
z2 = tensor.mul(tensor)
z3 = torch.rand_like(tensor)
torch.mul(tensor, tensor, out=z3)
```

```plaintext
tensor([[1., 0., 1., 1.],
        [1., 0., 1., 1.],
        [1., 0., 1., 1.],
        [1., 0., 1., 1.]])
```

The matrix multiplication rule is the same one that we are familiar with in linear algebra.

```python
y1 = tensor @ tensor.T # tensor.T returns the transpose of a tensor
y2 = tensor.matmul(tensor.T)
y3 = torch.rand_like(y1)
torch.matmul(tensor, tensor.T, out=y3)
```

```plaintext
tensor([[3., 3., 3., 3.],
        [3., 3., 3., 3.],
        [3., 3., 3., 3.],
        [3., 3., 3., 3.]])
```

###### Transfer Tensors

For the facility of calulation, we often need to transfer the tensor from CPU to GPU(In fact, it is the transfer from the memory to the video memory).

```python
if torch.cuda.is_available():
    tensor = tensor.to("cuda")
```

##### An important fact about tensor you need to know

Tensors on the CPU and NumPy arrays can convert to each other. They share the same underlying memory locations, and modifying one will modify the other. This is somewhat similar to the **shallow copy** in Python.

```python
t = torch.ones(5)
n = t.numpy()
```

```plaintext
t: tensor([1., 1., 1., 1., 1.])
n: [1. 1. 1. 1. 1.]
```

```python
t.add_(1) # in-place add
```

```plaintext
t: tensor([2., 2., 2., 2., 2.])
n: [2. 2. 2. 2. 2.]
```

```python
n = np.ones(5)
t = torch.from_numpy(n)
np.add(n, 1, out=n)
```

```plaintext
t: tensor([2., 2., 2., 2., 2.], dtype=torch.float64)
n: [2. 2. 2. 2. 2.]
```

#### Dataset & Dataloader

PyTorch provides two data primitives: `torch.utils.data.DataLoader` and `torch.utils.data.Dataset`. The `Dataset` stores samples along with their corresponding labels, while `DataLoader` wraps an iterable object around the `Dataset` to facilitate access to the samples.

Below is an example of how to load the Fashion-MNIST dataset from TorchVision. 

!!! 类型 info
    Fashion-MNIST is a clothing image dataset from Zalando, consisting of 60,000 training samples and 10,000 test samples. Each sample contains a 28×28 grayscale image, along with a label corresponding to one of the 10 categories.

```python
training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor()
)
```

Key params: `root="data"` specifies storage path; `train=True` fetches the training set, while `train=False` fetches the testing set; `download=True` auto-downloads data if missing; `transform=ToTensor()` converts images to PyTorch tensors (scaled to 0–1) for model input.

When training the model, we usually prefer to pass samples in "small batches", and shuffle the data anew in each epoch to reduce overfitting of the model. `DataLoader` is an iterable object that abstracts this complexity for us through a simple API.

```python
train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)
```

Key params: `batch_size=64` groups 64 samples per batch (enabling mini-batch gradient descent); `shuffle=True` randomizes data order before each epoch (avoids sequence bias).

```plaintext
[tensor([[[[0.0000, 0.0000, 0.0000,  ..., 0.0000, 0.0000, 0.0000],
          [0.0000, 0.0000, 0.0000,  ..., 0.0000, 0.0000, 0.0000],
          [0.0000, 0.0000, 0.0000,  ..., 0.0000, 0.0000, 0.0000],
          ...,
          [0.0000, 0.0000, 0.0000,  ..., 0.0000, 0.0078, 0.0000],
          [0.0000, 0.0000, 0.0000,  ..., 0.0000, 0.0000, 0.0000],
          [0.0000, 0.0000, 0.0000,  ..., 0.0000, 0.0000, 0.0000]]],
          ...
          ]),
tensor([9, 0, 1, 7, 3, 1, 0, ..., 1, 2, 7, 1])]
```

In our output, the batch is a tuple of length 2, corresponding to (image data tensor, label tensor), which is exactly in line with the data format for classification tasks.

The first tensor is a 4D tensor, which shape is [64, 1, H, W]. 64 = batch_size, 1 = single channel (grayscale image, such as MNIST), H/W is the height/width of the image; values are in [0, 1] (normalized).

The second tensor is a 1D tensor. Each element is an integer ranging from 0 to 9 (10 classification tasks, corresponding to the numbers 0 to 9).

#### Transform

The data does not always appear in the final processing form required by the machine learning algorithm for training. We use transformations to perform certain operations on the data to make it suitable for training. 

All TorchVision datasets have two parameters - `transform` for modifying features and `target_transform` for modifying labels. The `torchvision.transforms` module provides many commonly used ready-made transformations other than `ToTensor`, such as `Resize`, `Normalize` and so on.

```python
ds = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor(),
    target_transform=Lambda(lambda y: torch.zeros(10, dtype=torch.float).scatter_(0, torch.tensor(y), value=1))
)
```

`ToTensor` converts `PIL images` or `NumPy ndarrays` into `FloatTensors` and scales the pixel intensity values of the images to the range of `[0., 1.]`.

The `Lambda` transformation applies any user-defined `lambda` function. Here, we have defined a function that converts integers into one-hot encoded tensors. It first creates a zero tensor of size 10 (the number of labels in the dataset), and calls `scatter_`, a function that assigns a value of 1 at the index where the label y is given. For example, the integer 9 is converted into the tensor below.

```plaintext
tensor([0., 0., 0., 0., 0., 0., 0., 0., 0., 1.])
```

#### Neural Network Building

A neural network is composed of layers/modules that perform operations on data. The `torch.nn` namespace provides all the building blocks needed to construct a neural network. Every module in PyTorch is a subclass of `nn.Module`. The neural network itself is a module consisting of other modules (layers). This nested structure allows for the easy construction and management of complex architectures. 

In the following section, we will construct a neural network to classify the images in the FashionMNIST dataset.

We define the neural network by subclassing `nn.Module` and initialize the neural network layers in the `__init__` method. Each `nn.Module` subclass implements the operations on the input data in the `forward` method.

```python
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten() # flatten the tensor into a 1D form
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNetwork() # instantiatin
```

`nn.Sequential` is an ordered container for modules. Data passes through all the modules in the defined sequence.

```plaintext
NeuralNetwork(
  (flatten): Flatten(start_dim=1, end_dim=-1)
  (linear_relu_stack): Sequential(
    (0): Linear(in_features=784, out_features=512, bias=True)
    (1): ReLU()
    (2): Linear(in_features=512, out_features=512, bias=True)
    (3): ReLU()
    (4): Linear(in_features=512, out_features=10, bias=True)
  )
)
```

To use the model, we pass the input data to it. This will execute the `forward` method of the model, but do not directly call `model.forward()`! 

```python
X = torch.rand(3, 28, 28)
logits = model(X) #call forward function of model
```

Let's take a look at what happens when a small batch of 3 images each with a size of 28x28 passes through the network.

`nn.Flatten()` convert each 2D 28x28 image into a continuous array of 784 pixel values (the mini-batch dimension (at dim=0) remains unchanged).

The shape of X after `nn.Flatten()`
```plaintext
torch.Size([3, 784])
```

`nn.Linear()` is a module that applies a linear transformation to the input using the weights and biases it stores.

The shape of X after `nn.Linear()`
```plaintext
torch.Size([3, 512])
```

Nonlinear activation is crucial for creating complex mappings between the model's input and output. They are applied after linear transformations to introduce nonlinearity and assist neural networks in learning various phenomena.

In this model, we use `nn.ReLU` between the linear layers, but there are other activations that can introduce nonlinearity into the model, such as `nn.Sigmoid`, `nn.Tanh` and so on.

Before `nn.ReLU`
```plaintext
tensor([[-0.1648,  0.1515, -0.0643, -0.0686, -0.1935, -0.0104,  0.0777,  0.0397,
          ...
          0.4258, -0.1887,  0.0153, -0.5413],
        ...
        ])
```

After `nn.ReLU`
```plaintext
tensor([[0.0000, 0.1515, 0.0000, 0.0000, 0.0000, 0.0000, 0.0777, 0.0397, 0.0143,
         ...
         0.0153, 0.0000],
        ...
        ])
```

The final returned result of `forward` method is a 2D tensor, where dim=0 corresponds to the 10 original predicted values for each output (one for each class), and dim=1 corresponds to each value of each output.

```plaintext
tensor([[ 0.0433,  0.0189,  0.0956, -0.0225,  0.1059, -0.0583,  0.0164, -0.0102,
          0.1299,  0.0205]
          ...
          ])
```

The last linear layer of the neural network returns the original values within the [-inf, inf] range - these values will be passed to the `nn.Softmax` module. The logits are scaled to values within the [0, 1] range, representing the model's predicted probabilities for each class. The `dim` parameter indicates along which dimension the values must sum up to 1.

```python
pred_probab = nn.Softmax(dim=1)(logits)
y_pred = pred_probab.argmax(1)
```

After Softmax
```plaintext
tensor([[0.1008, 0.0983, 0.1062, 0.0944, 0.1073, 0.0910, 0.0981, 0.0955, 0.1099,
         0.0985]
         ...
         ])
```

So the predicted class is 8.

##### Parameters of Model

Many layers in neural networks are parameterized, meaning they have relevant weights and biases that are optimized during the training process. We use the `parameters()` or `named_parameters()` methods to access these parameters.

```plaintext
Layer: linear_relu_stack.0.weight | Size: torch.Size([512, 784]) | Values : tensor([[ 0.0132,  0.0100,  0.0079,  ..., -0.0049,  0.0221,  0.0189],
        [ 0.0039,  0.0305, -0.0061,  ..., -0.0266,  0.0200,  0.0260]],
       grad_fn=<SliceBackward0>) 

Layer: linear_relu_stack.0.bias | Size: torch.Size([512]) | Values : tensor([-0.0122, -0.0318], grad_fn=<SliceBackward0>) 
```

#### Autograd of PyTorch

When training neural networks, the most commonly used algorithm is **backpropagation**. In this algorithm, the parameters (model weights) are adjusted based on the **gradient** of the loss function with respect to the given parameters. 

To calculate these gradients, PyTorch has a built-in differentiation engine called `torch.autograd`. It supports the automatic calculation of gradients for any computational graph. 

Consider the simplest single-layer neural network, with input x, parameters w and b, and some loss function. It can be defined in PyTorch as follows.

```python
x = torch.ones(5)  # input tensor
y = torch.zeros(3)  # expected output
w = torch.randn(5, 3, requires_grad=True)
b = torch.randn(3, requires_grad=True)
z = torch.matmul(x, w) + b
loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
```

In this network, w and b are **parameters** that we need to optimize. Therefore, we need to be able to calculate the gradients of the loss function with respect to these variables. To achieve this, we set the `requires_grad` attribute for these tensors. 

The function that we use to construct the computational graph using tensors is actually an object of the `Function` class. This object knows how to compute the function in the forward direction, as well as how to calculate its derivatives during the backward propagation step. The reference to the backward propagation function is stored in the `grad_fn` attribute of the tensor.

```plaintext
Gradient function for z = <AddBackward0 object at 0x00000173269BAFB0>
Gradient function for loss = <BinaryCrossEntropyWithLogitsBackward0 object at 0x0000017327B28250>
```

#### Gradient Computation

In order to optimize the weights of the parameters in the neural network, we need to calculate the derivatives of the loss function with respect to the parameters. To calculate these derivatives, we call `loss.backward()`. 

```python
loss.backward()
```

The values from `w.grad` and `b.grad`
```plaintext
tensor([[0.2723, 0.1829, 0.3119],
        [0.2723, 0.1829, 0.3119],
        [0.2723, 0.1829, 0.3119],
        [0.2723, 0.1829, 0.3119],
        [0.2723, 0.1829, 0.3119]])
tensor([0.2723, 0.1829, 0.3119])
```

By default, all tensors with `requires_grad=True` track their computational history and support gradient calculation. However, in some cases we do not need to do this. For example, when we have finished training the model and only want to apply it to certain input data, that is, when we only want to perform forward computations on the network. We can stop tracking the computations by enclosing our calculation code within a `torch.no_grad()` block.

```python
with torch.no_grad():
    z = torch.matmul(x, w) + b
```

Another way to achieve the same result is to use the `detach()` method on the tensor.

```python
z_det = z.detach()
```

#### Training Pipeline

Now that we have the model and the data, it's time to train, validate and test our model by optimizing the model parameters. Training the model is an iterative process; in each iteration, the model makes a guess about the output, calculates the error (loss) of its guess, collects the derivative of the error with respect to its parameters (as we saw in the previous section), and uses gradient descent to optimize these parameters.

##### Hyperparameter

**Hyperparameters** are adjustable parameters that allow you to control the model optimization process. Different values of hyperparameters will affect the training and convergence speed of the model. 

We define the following hyperparameters for the training:
- Number of epochs - The number of iterations performed on the dataset. 
- Batch size - The number of data samples that are transmitted through the network before updating the parameters. 
- Learning rate - The extent to which model parameters are updated during each batch. A smaller value results in a slower learning speed, while a larger value may lead to unpredictable behavior during the training process.

```python
learning_rate = 1e-3
batch_size = 64
epochs = 5
```

##### Loss Function

When given some training data, our untrained network may not be able to provide correct results. The **loss function** measures the degree of difference between the obtained results and the target values. We hope to minimize the loss function during the training process. To calculate the loss, we make predictions using the input of the given data samples and compare the predicted results with the true data labels. 

Common loss functions include `nn.MSELoss` (mean squared error), which is suitable for regression tasks, and `nn.NLLLoss` (negative log-likelihood), which is suitable for classification tasks. `nn.CrossEntropyLoss` combines `nn.LogSoftmax` and `nn.NLLLoss`.

```python
loss_fn = nn.CrossEntropyLoss()
```

##### Optimizer

**Optimization** refers to the process of adjusting model parameters to reduce the model error in each training step. The optimization algorithm defines how to carry out this process (in this case, we use stochastic gradient descent). All optimization logic is encapsulated in the optimizer object. Here, we use the `SGD` optimizer; in addition, PyTorch also provides many different optimizers, such as `ADAM` and `RMSProp`, which are more suitable for different models and data types. 

We initialize the optimizer by registering the parameters of the model to be trained and passing in the learning rate hyperparameter.

```python
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
```

In the training loop, the optimization is carried out in three steps:
1. Call `optimizer.zero_grad()` to reset the gradients of the model parameters. By default, the gradients are accumulated; to prevent double counting, we explicitly set them to zero in each iteration. 
2. Use `loss.backward()` to perform backpropagation to calculate the predicted loss. PyTorch stores the gradients of the loss with respect to each parameter. 
3. After obtaining the gradients, we call the `optimizer.step()` to adjust the parameters based on the gradients collected during backpropagation.

##### Final Implementation

```python
def train_loop(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    # Set the model to training mode - important for batch normalization and dropout layers
    # Unnecessary in this situation but added for best practices
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        # Compute prediction and loss
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss, current = loss.item(), batch * batch_size + len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")


def test_loop(dataloader, model, loss_fn):
    # Set the model to evaluation mode - important for batch normalization and dropout layers
    # Unnecessary in this situation but added for best practices
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0

    # Evaluating the model with torch.no_grad() ensures that no gradients are computed during test mode
    # also serves to reduce unnecessary gradient computations and memory usage for tensors with requires_grad=True
    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")
```

### 4 Results and Analysis

We construct this simple neural network and train 10 epoches on the the Fashion-MNIST dataset.

```plaintext
Epoch 1
-------------------------------
loss: 2.302515  [   64/60000]
loss: 2.283142  [ 6464/60000]
loss: 2.272285  [12864/60000]
loss: 2.268385  [19264/60000]
loss: 2.249277  [25664/60000]
loss: 2.225628  [32064/60000]
loss: 2.232417  [38464/60000]
loss: 2.204844  [44864/60000]
loss: 2.210108  [51264/60000]
loss: 2.180257  [57664/60000]
Test Error: 
 Accuracy: 46.9%, Avg loss: 2.167746 

Epoch 2
-------------------------------
loss: 2.175411  [   64/60000]
loss: 2.157918  [ 6464/60000]
loss: 2.114223  [12864/60000]
loss: 2.138424  [19264/60000]
loss: 2.083657  [25664/60000]
loss: 2.026109  [32064/60000]
loss: 2.060188  [38464/60000]
loss: 1.989778  [44864/60000]
...
Test Error: 
 Accuracy: 71.0%, Avg loss: 0.785914
```

We can see that the training loss gradually decreases to 0.785914 and the testing accuracy reaches to 71.0% after 10 epoches of training, which proves that our implementation of neural network and training pipeling is effective.

Now, let's see how to save our trained model.

#### Save and Load the Model

##### Saving and loading model weights

The parameters learned by the PyTorch model are stored in an internal state dictionary, known as `state_dict`. These can be persisted using the `torch.save` method.

```python
torch.save(model.state_dict(), 'model_weights.pth')
```

To load the model weights, you need to first create an instance of the same model, and then use the `load_state_dict()` method to load the parameters.

```python
model = NeuralNetwork()
model.load_state_dict(torch.load('model_weights.pth', weights_only=True))
model.eval()
```

##### Saving and loading models with shapes

When loading the model weights, we need to first instantiate the model class because the class defines the structure of the network. We may want to save the structure of this class along with the model. In this case, we can pass the model (instead of `model.state_dict()`) to the saving function.

```python
torch.save(model, 'model.pth')
```

Then we can load the model according to the following example. 

```python
model = torch.load('model.pth', weights_only=False)
```

### 5 Conclusion

This experiment successfully completed an introductory practice of PyTorch, enabling systematic mastery of the core workflow for deep learning model development. Through the experiment, we proficiently applied tensor initialization, operations, and device migration, understood the data loading mechanism of `Dataset` and `DataLoader`, mastered `Transform` data preprocessing methods, and constructed a simple multi-layer perceptron (MLP) model based on `nn.Module`. Additionally, we gained an in-depth understanding of PyTorch’s automatic differentiation principle and implemented a complete training pipeline including loss function definition, optimizer configuration, forward propagation, and backpropagation. Furthermore, we mastered the methods for saving and loading model weights and complete models, laying a solid foundation for subsequent model deployment.