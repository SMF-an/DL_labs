## Lab4 -- Residual Network and Image Recognition

史沐凡
23307130075

### 1 CIFAR-10

**CIFAR-10** is an established computer-vision dataset used for object recognition. It is a subset of the 80 million tiny images dataset and consists of 60,000 32x32 color images containing one of 10 object classes, with 6000 images per class. It was collected by Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton.

Compared with the MNIST dataset, CIFAR-10 has the following differences:
- CIFAR-10 is a 3-channel color RGB image, while MNIST is a grayscale image.
- The image size of CIFAR-10 is 32×32, while that of MNIST is 28×28, which is slightly larger than MNIST.

#### Data Augmentation

To address overfitting, we employ **data augmentation**. Randomly altering the training samples can reduce the model's reliance on certain attributes, enhancing the generalization ability of the model

In order to obtain definite results during the prediction process, we usually only apply image augmentation to the training samples, but do not use the image augmentation with random operations during the prediction.

![sample](figs/cifar10/sample.jpg)

##### 1 Flip

```python
transforms.RandomHorizontalFlip(p=0.5)
transforms.RandomVerticalFlip(p=0.5)
```

This operation randomly performs mirror flipping on the image, by the horizontal or vertical way. `p=0.5` is the probability of this operation occurring.

![hflip](figs/cifar10/hflip.png)
![vflip](figs/cifar10/vflip.png)

Flipping an image left and right usually does not change the category of the object. It is the earliest and most widely used image augmentation method. Up-down flipping is not as universal as left-right flipping. However, at least for the sample images, up-down flipping does not cause recognition obstacles.

##### 2 Crop

```python
transforms.RandomResizedCrop(size=(height, width), scale=(0.8, 0.8), ratio=(width/height, width/height))  
```

This operation randomly performs cropping on the image. `scale=(0.8, 0.8)` is the proportion of the cropped area's size to the original image's size.

![crop](figs/cifar10/crop.png)

By randomly cropping the image, objects can appear at different positions in the image at different scales, which can also reduce the model's sensitivity to the target position.

##### 3 Blur

```python
transforms.GaussianBlur(kernel_size=15, sigma=(5.0, 5.0))
```

This operation applies Gaussian blur to the image. The parameters are related to the blurring kernel.

![blur](figs/cifar10/blur.png)

##### 4 Affine

```python
affine_transform = transforms.RandomAffine(
    degrees=30,  
    translate=(0.1, 0.1),  
    scale=(0.9, 0.9), 
    fill=0.5 
)
```

This operation performs affine transform on the image, integrating rotation, translation and scaling. `degrees=30` is the angle of rotation; `translate=(0.1, 0.1)` is the horizontal or vertical translation ratio; `scale=(0.9, 0.9)` is the scaling factor; `fill=0.5` is the fill color of the blank area after transformation.

![affine](figs/cifar10/affine.png)

##### 5 Color Jitter

```python
color_transform = transforms.ColorJitter(
    hue=(-0.1, 0.1),        
    saturation=(0.5, 1.8),  
    brightness=(0.7, 1.4),  
    contrast=(0.6, 1.9)     
)
```

This operation performs pixel-level color enhancement, adjusting hue, saturation, brightness, and contrast. `hue=(-0.1, 0.1)` is the range of hue shift; `saturation=(0.5, 1.8)` is the range of saturation scaling; `brightness=(0.7, 1.4)` is the range of brightness scaling; `contrast=(0.6, 1.9)` is the range of contrast scaling.

![color](figs/cifar10/color.png)

##### 6 Noise

```python
def add_uniform_noise(img, noise_level=0.1):
    noise = torch.rand_like(img) * noise_level
    return img + noise
```

This operation adds uniform noise to the image.

![noise](figs/cifar10/noise.png)

##### 7 Gradient

```python
def add_gradient(img, direction="horizontal"):
    c, h, w = img.shape
    if direction == "horizontal":
        grad = torch.linspace(0, 1, w).repeat(h, 1).unsqueeze(0).repeat(c, 1, 1).to(device)
    else:
        grad = torch.linspace(0, 1, h).repeat(w, 1).t().unsqueeze(0).repeat(c, 1, 1).to(device)
    grad_img = img * (1 - grad) + grad * 1.0  
    return grad_img
```

This operation performs the gradient superposition of images, simulating uneven lighting or gradient shadows.

![hgrad](figs/cifar10/hgrad.png)
![vgrad](figs/cifar10/vgrad.png)

### 2 VGG-16

**VGG-16** is a deep convolutional neural network architecture developed by the Visual Geometry Group at the University of Oxford. It ranked second in the 2014 ImageNet Large Scale Visual Recognition Challenge (ILSVRC), just behind GoogleNet.

#### Model Architecture

![structure](figs/vgg16/structure.png)

```python
class VGG16(nn.Module):
    def __init__(self, num_classes=10):
        super(VGG16, self).__init__()
        self.features = nn.Sequential(
            # Conv Layer block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Conv Layer block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Conv Layer block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Conv Layer block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Conv Layer block 5
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
```

##### 3×3 Convolution Kernel

We can find that VGG16 all uses **3×3 convolution kernels**, no other shapes of kernels. It did so for following reasons:

1. The **receptive field** of a convolutional kernel refers to the area of the original image that the convolution operation can cover, which is crucial for feature extraction. The core innovation of VGG is that stacking multiple 3×3 convolutional kernels is completely equivalent to a single large convolutional kernel in terms of the receptive field, but it has fewer parameters and stronger nonlinearity. For example, assuming the stride is 1, the receptive field of three stacked 3×3 convolution kernels is equivalent to that of one 7×7 convolutional kernel. But the number of parameters of the former one is \(3 \times (3 \times 3 \times C \times C) = 27 C^2\) (assume that the number of input and output channels is both C), while the number of parameters of the latter one is \(7 \times 7 \times C \times C = 49 C^2\). So the number of parameters of three stacked 3×3 convolution kernels is less!

2. The small kernel stacking can lead to deeper layers of the network, thereby enhancing the nonlinear fitting ability of the model.

This design also became a classic paradigm for subsequent CNNs (such as ResNet, DenseNet, etc., all continued the idea of stacking small convolutional kernels), proving the universality and superiority of 3×3 convolutional kernels in image feature extraction.

##### Downsampling and Doubling Channels

In the architecture of VGG16, we can also find that downsampling the feature map by a factor of two while doubling the number of channels is a common strategy. Downsampling is usually achieved through `nn.MaxPool2d(kernel_size=2, stride=2)`, which reduces the height and width of the feature map to 1/2 of their original size. The doubling of the number of channels is achieved through the `out_channels` parameter of the convolutional layer. The composition of these two operations gradually enhance the network's ability to model complex features under the premise of efficient computing.

#### Training

When we start to train the model, we find some problems:
1. The training loss does not decrease and remains at a high value.
2. The accuracy on the validation set remains consistently close to random guessing (on the CIFAR-10 dataset, the value is 10%).

![before](figs/vgg16/before.png)

To find out the problem, we debug and breakpoint the program and check the values of weight gradient of each layer. We find something.

```python
model.features[0].weight.grad.mean().item()
```

In the previous few epochs, the values of gradient are generally less than 1e-8, which are very small numbers and . And after a certain epoch, all gradients become zero!

Why does this thing happen? It's the classic problem of **gradient disappearing**. The input distribution of each layer will undergo significant changes as the parameters of the previous layer are updated. This distribution shift will be magnified layer by layer along the network, and at the deeper layers, the input distribution may have significantly deviated from the effective working range of the activation function. For example, if the mean value of the input at a certain layer is severely negative (all values are -5 to -10), the output of ReLU will be all 0, and at this point the derivative of ReLU is also 0. The gradient ceases at this layer and during backpropagation, the gradients of the shallow network are all "zeroed out". This is why we see "gradients of each layer being 0" in Debug. Thus, when the gradient is 0, the optimizer cannot update any parameters and the network learn nothing.

So how to solve this problem? We add the **batchnorm** layer before every ReLU. BN forces the input distribution of each layer to be fixed within the range of "mean ≈ 0, variance ≈ 1". The normalized input precisely falls within the effective working area of the ReLU activation function. So the derivative is not zero, and the gradient can smoothly pass from the deep network to the shallow network. The training process could continue normallly.

![result](figs/vgg16/result.png)

Through this experience, we realize the importance of batchnorm layer in training. This also confirms a consensus in deep learning: BatchNorm is the standard for training deep networks.

### 3 ResNet-18

For VGG-19 and GoogLeNet-22, does the accuracy of the network increase as the number of layers increases? There exist some common issues:
- Consumption of computing resources - GPU
- The model is prone to overfitting - regularization
- The occurrence of vanishing gradient/exploding gradient problems - ?

As the number of layers in the network increases, a **degradation** phenomenon occurs: as the number of layers increases, the training loss gradually decreases and then tends to saturate. When you further increase the depth of the network, the training loss actually increases. <u>Note that this is not overfitting, as in overfitting, the training loss continuously decreases.</u>

ResNet constructs the network by introducing **residual blocks**, enabling the network to be deeper while maintaining high accuracy.

#### Residual Block

![block](figs/ResNet18/block.png)

In each residual block, the input is directly added to the output of the convolutional layer through a **shortcut connection**, which enables the network to more easily learn the identity mapping and thereby alleviates the problem of vanishing gradients.

```python
class BasicBlock(nn.Module):
    def __init__(self, in_planes, out_planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_planes)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != out_planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_planes)
            )

    def forward(self, x):
        out = nn.ReLU()(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return nn.ReLU()(out)
```

```mermaid
flowchart TD
    subgraph 输入
        A[输入特征图: batch, in_planes, H, W]
    end

    subgraph 主卷积路径
        B[conv1: 3x3, stride=stride, padding=1]
        C[bn1: BatchNorm2d]
        D[ReLU]
        E[conv2: 3x3, stride=1, padding=1]
        F[bn2: BatchNorm2d]
    end

    subgraph Shortcut路径
        G{维度是否匹配? stride=1且in_planes=out_planes}
        H[恒等映射: 直接传递输入]
        I[1x1卷积: 调整通道数和尺寸]
        J[bn: BatchNorm2d]
    end

    subgraph 输出
        K[相加: 主路径输出 + shortcut输出]
        L[ReLU]
        M[输出特征图: batch, out_planes, H', W']
    end

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F

    A --> G
    G -- 是 --> H
    G -- 否 --> I
    I --> J

    F --> K
    H --> K
    J --> K
    K --> L
    L --> M
```

#### Model Architecture

```python
class ResNet18(nn.Module):
    def __init__(self):
        super(ResNet18, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        self.linear = nn.Linear(512, 10)

    def _make_layer(self, in_planes, out_planes, blocks, stride):
        strides = [stride] + [1]*(blocks-1)
        layers = []
        for stride in strides:
            layers.append(BasicBlock(in_planes, out_planes, stride))
            in_planes = out_planes
        return nn.Sequential(*layers)

    def forward(self, x):
        x = nn.ReLU()(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = nn.AvgPool2d(4)(x)
        x = x.view(x.size(0), -1)
        x = self.linear(x)
        return x
```

##### Downsample

We can find that the downsampling operation in ResNet is achieved through convolutional layer with `stride=2`, instead of Pooling layer. The doubling of the number of channels is also achieved in the same convolutional layer. This one-step solution design can efficiently achieve the dimension matching of residual connections and simplify the network structure. Another reason is that the downsampling in the pooling layer is a fixed operation without parameters, and it inevitably leads to the loss of local details (for example, max pooling only retains the local maximum value and discards other pixels). However, the convolutional layer with stride is a parameterized learnable layer. While downsampling, it can optimize the convolution kernel parameters through backpropagation, adaptively extracting the most critical features during the downsampling process.

##### Global Average Pooling

ResNet uses **global average pooling** (GAP) at the end of the network to replace the fully connected layer. GAP compresses the H×W feature map of each channel into a single value (i.e., C×H×W → C×1×1), which significantly reduces the number of parameters (avoiding the large number of parameters of traditional fully connected layers) and lowers the risk of overfitting.

#### Training Strategy

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
```

This is the commonly used cosine annealing learning rate scheduler. Its core function is to make the learning rate change periodically according to a cosine curve over the training epochs (gradually decreasing to the minimum value and then optionally rising), thereby helping the model fine-tune parameters in the later training stage and escape from local optimal solutions. For the first \(T_{\text{max}}\) epochs, the learning rate smoothly decreases from the initial value to \(\eta_{\text{min}}\) (the descending part of the cosine curve). If the training exceeds \(T_{\text{max}}\) epochs, the learning rate remains unchanged (keeping at \(\eta_{\text{min}}\)). And if `T_0` is set (for advanced usage), the learning rate will periodically rise and then fall again. It's better to set `eta_min=1e-5` to avoid training stagnation.

The network has a very deep structure and is more difficult to converge, so it needs more epoches to train.

![result](figs/ResNet18/result.png)

### 4 Conclusion

We built a CIFAR-10 pipeline with strong data augmentation and implemented both VGG-16 (with BatchNorm to stabilize gradients) and ResNet-18 (residual blocks, stride-based downsampling, GAP) to address optimization and degradation issues in deeper nets. BatchNorm solved the vanishing-gradient problem in VGG, leading to meaningful training, while residual connections in ResNet preserved accuracy at greater depth and benefited from cosine learning-rate scheduling. Future improvements include stronger regularization/augmentation (e.g., CutMix, MixUp), longer training with tuned schedulers, and lightweight ensembling of VGG and ResNet variants to further boost accuracy.