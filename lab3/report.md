## Lab3 -- Convolutional Neural Network

史沐凡
23307130075

### 1 Introduction

Two problems exist in the multi-layer perceptron model:
1. Pixels in the same column that are adjacent to each other in the image may be far apart in the input vector, and the patterns they form may be difficult for the model to recognize.
2. For large-sized input images, using fully connected layers can easily lead to an overly large model.

The **convolutional** layer attempts to solve these two problems. On the one hand, the convolutional layer retains the input shape, enabling the effective recognition of the correlation of pixels in both the height and width directions of the image. On the other hand, the convolutional layer avoids overly large parameter sizes by repeatedly applying the same convolutional kernel to different positions of the input through a sliding window.

### 2 Experimental Setup

- Python
- Python virtual environment management tool (like anaconda, uv)
- PyTorch 
- CUDA (if there's a GPU on your device)

### 3 Experimental Procedure

#### LeNet

**LeNet** was born in 1994 and is one of the earliest convolutional neural networks, which has promoted the development of the field of deep learning. After many successful iterations since 1988, this pioneering work completed by Yann LeCun was named LeNet5.

##### Data Preprocessing

```python
import torch
import torchvision
import torchvision.transforms as transforms

transform = transforms.Compose(
    [transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))])

batch_size = 64

training_data = torchvision.datasets.FashionMNIST('./data', train=True, transform=transform, download=True)
test_data = torchvision.datasets.FashionMNIST('./data', train=False, transform=transform, download=True)

train_dataloader = torch.utils.data.DataLoader(training_data, batch_size=batch_size, shuffle=True)
test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False)

# Report split sizes
print('Training set has {} instances'.format(len(training_data)))
print('Validation set has {} instances'.format(len(test_data)))
```

`torchvision.transforms` is a module which provides image transformation functions for preprocessing and augmenting image data in deep learning workflows. `transforms.ToTensor()` converts the original image (like `PIL.Image` or `numpy.ndarray`) to `torch.Tensor`. `transforms.Normalize((0.5,), (0.5,))` normalizes the tensor: $ output = \frac{input - mean}{std} $. The first tuple (0.5,) represents the mean of a single-channel image. The second tuple (0.5,) represents the standard deviation of a single-channel image. After normalization, the final pixel value range is [-1, 1].

##### Network Architecture

```python
import torch.nn as nn

class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120), nn.Sigmoid(),
            nn.Linear(120, 84), nn.Sigmoid(),
            nn.Linear(84, 10))

    def forward(self, x):
        x = self.net(x)
        return x
```

###### Structural Details

![structure](figs/LeNet/structure.png)

1. Layer C1 is a convolutional layer with six 5 * 5 convolutional kernels, and the size of the feature map is 28 * 28;
2. Layer S2 is a subsampling/pooling layer that outputs 6 feature maps of size 14 * 14;
3. Layer C3 is a convolutional layer with 16 5 * 5 convolutional kernels, and the size of the feature map is 10 * 10;
4. Layer S4 is similar to S2, with a size of 2 * 2, and outputs 16 5 * 5 feature maps;
5. Layer C5 is a convolutional layer with 120 5 * 5 convolutional kernels. Each unit is connected to the 5 * 5 neighborhood of all 16 feature maps on S4;
6. Layer F6 is fully connected to C5, and outputs 84 feature maps.

###### Convolutional Layer

`nn.Conv2d(1, 6, kernel_size=5, padding=2)` defines a 2D convolutional layer, designed to extract spatial features from images. 

Key Parameter Breakdown:
`1`: in_channels - Number of input channels (1 for grayscale images like MNIST; 3 for RGB).
`6`: out_channels – Number of learnable convolutional kernels (filters) in the layer; outputs a 6-channel feature map.
`kernel_size=5`: Size of the square convolutional kernel (5×5 pixels), which slides over the input to compute local feature responses.
`padding=2`: Zero-padding applied to all four sides of the input (2 pixels of 0s added to top/bottom/left/right). This ensures the spatial dimensions of the input and output feature maps are identical (no spatial shrinkage).

The standard formula for 2D convolution output size:
$$
output\_size = (input\_size - kernel\_size + 2 * padding) // stride + 1
$$

This convolutional layer extracts low-level features (e.g., edges, textures) from image input, using 6 unique 5×5 kernels. Padding preserves spatial resolution, avoiding information loss.

###### Pooling Layer

`nn.AvgPool2d(kernel_size=2, stride=2)` defines a 2D average pooling layer, which is a core downsampling operation for CNN. It reduces the spatial dimensions (height/width) of feature maps while preserving the number of channels, with deterministic (non-learnable) behavior.

Key Parameter Breakdown:
`kernel_size=2`: Defines a 2×2 square pooling window that slides over the input feature map. For each window position, the layer computes the arithmetic mean of all pixel values within the 2×2 region—this averages local spatial information into a single value.
`stride=2`: Sets the step length (2 pixels) the pooling window moves horizontally/vertically. Since stride matches `kernel_size`, there is no overlap between adjacent 2×2 windows, ensuring efficient downsampling.

This pooling layer merges fine-grained local features (e.g., edge responses from a conv layer) into coarser, more representative features and also makes the model robust to small spatial shifts (e.g., slight misalignment of handwritten digits in MNIST).

The result of the baseline implementation is 
![baseline](figs/LeNet/baseline.png)

###### Tensor in the CNN

We should notice that the output of convolutional layer and pooling layer is a 4-dimensional tensor -- [B, C, H, W]. The 1st parameter means the batch size; the 2nd parameter means the number of channels; the 3rd and 4th respectively means the height and width of the image (or the feature map). `nn.Flatten()` converts the [B, C, H, W] tensor to the [B, C * H * W] tensor, which can be input to the fully connected layer.

##### Advancement on Training Recipe

Based on the original implementation, we made the following advancements on the training recipe:
- Change the optimizer to `SGD + momentum=0.9` (utilize momentum to accelerate convergence and reduce oscillations)
- Add a learning rate scheduler to dynamically adjust the learning rate

##### BatchNorm

The feature distribution output by the convolutional layer changes with training (due to the shift of internal covariates), causing the model to constantly adapt to the distribution, resulting in slow and unstable convergence.

After the convolutional layer and before the activation function, `BatchNorm2d` is added to standardize the feature distribution (mean ≈ 0, variance ≈ 1), which significantly accelerates convergence and reduces training oscillations.

After our advancements, the result is 
![result](figs/LeNet/result.png)

CNN achieved better performance than MLP!

##### Feature Map

We select an image from the FashionMNIST testing set as the input of the network and see the intermediate results after it passes through each layer. The intermediate results generated by convolutional layers are called **feature map**. Each feature map captures specific patterns or features from the input -- such as edges, textures, or more abstract structures -- depending on the kernel's learned weights. 

![input_image](figs/LeNet/input_image.png)

![Conv1](figs/LeNet/Conv1.png)

This is the first feature extraction of images on the network. The six channels respectively capture low-level visual features.
- Some channels (such as Ch0, Ch1) clearly retain the edge contours of the shoes (such as the dividing lines between the upper and the sole of the shoes).
- Some channels (such as Ch3, Ch5) focus on capturing the texture details of the shoe surface (such as the light and dark changes on the surface of the shoes).

![Sigmoid1](figs/LeNet/Sigmoid1.png)

The Sigmoid function compresses the numerical values of the convolution output to the range of (0, 1), achieving the effect of enhancing effective features and suppressing irrelevant information.

The feature maps after Sigmoid have a more distinct black-and-white contrast. For example, the edge of the shoes in Ch0 is clearer, and the dark part in Ch1 is darker.

The values of the invalid areas (such as the background) are compressed to be close to 0 (more dark), while the effective features (such as the key edges of the shoes) are highlighted (more bright), reducing interference in subsequent calculations.

![Pool1](figs/LeNet/Pool1.png)

The core function of average pooling is to retain overall features and discard local details.

The feature map is more blurry than the output of the convolution layer because the average calculation smooths the pixel differences, but the overall outline of the shoes (such as the position of the toe and heel) can still be recognized.

![Conv2](figs/LeNet/Conv2.png)

This layer combines the lower-level features (edges, textures) to extract more abstract local shape features.

It is difficult to directly see the complete shape of the original shoes in the feature map. Rather, it is more like a combination of local features. The 16 channels are more finely divided: some channels (such as Ch3, Ch11) may focus on capturing the raised features of the shoe head, while others (such as Ch12, Ch15) may pay attention to the straight edges of the shoe sole.

![Sigmoid2](figs/LeNet/Sigmoid2.png)

Similar to the effect of the first layer of Sigmoid function, this layer further strengthens the key features.

![Pool2](figs/LeNet/Pool2.png)

This is the final downsampling step of the convolution part, and the features enter the high-level abstraction stage.

The feature map size is only 5x5, and the spatial details almost disappear. What is retained are the most core semantic features of the shoes. Each channel's feature map presents a highly abstract pattern encoding, and these encodings will be used as the input for the fully connected layer and ultimately for classification decisions.

In conclusion, from the input image to the final layer of pooling, the feature changes exhibit three key trends:
- From concrete to abstract: from raw pixels → edges / textures → local shapes → high-level semantic features, gradually moving away from the visual appearance of the original image and extracting the core information for class discrimination.
- Size gradually shrinks: 28x28 → 14x14 → 10x10 → 5x5. Through pooling and convolution downsampling, redundant information is reduced, focusing on key features.
- Channel number increases + specialization refinement: 6 → 16. More channels mean that the network can learn more complex feature patterns, and each channel focuses on different discriminative features (complementarity).

This process perfectly embodies the design concept of CNN: through layer-by-layer extraction and abstraction, the network "sees" not pixels, but the essential features that can be directly used for classification (such as the key structure of "shoes", rather than the specific position or brightness of shoes in a certain image).

##### Improvement on Model Architecture

We made some improvements on the model architecture, mainly on the feature extraction section:
- Smaller, stacked 3x3 convolutions instead of large 5x5 kernels
  Two stacked 3x3 convolutions have the same effective receptive field as one 5x5 convolution (capturing the same spatial range) but with fewer parameters (3x3x2 = 18 vs. 5x5 = 25). This reduces computational cost while introducing more non-linearities, enabling the model to learn more complex feature combinations.
- Increased number of channels
  Expanding channels from 6→16→32 allows the network to learn more diverse features. Each channel specializes in detecting distinct patterns, providing richer representations for distinguishing between FashionMNIST classes.
- Feature extraction before downsampling
  Each block stacks two convolutions before pooling. This lets the network first extract fine-grained features from the current resolution, then use pooling to reduce spatial size only after meaningful patterns are captured. This avoids discarding critical details early.

Through above improvements, we achieve higher score:
![result1](figs/LeNet/result1.png)

#### AlexNet

**AlexNet** is the name of a convolutional neural network. Initially, it was used with CUDA to run on GPU support. AlexNet was designed by Alex Krizhevsky, who won the ImageNet competition in 2012. The error rate of this network was reduced by more than 10% compared to the previous champion, and was 10.8 percentage points higher than the runner-up. AlexNet was designed by the SuperVision group at the University of Toronto, consisting of Alex Krizhevsky, Geoffrey Hinton, and Ilya Sutskever.

##### Data Preprocessing

```python
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
```

The input image resolution of AlexNet is 224x224, so we need to resize the images from the dataset.

##### Network Architecture

```python
class AlexNet(nn.Module):
    def __init__(self, num_classes=10):
        super(AlexNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256 * 6 * 6, 4096),  
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 256 * 6 * 6)
        x = self.classifier(x)
        return x
```

![structure](figs/AlexNet/structure.png)

- The convolution window shape in the first layer of AlexNet is 11×11. Since the height and width of most images in ImageNet are more than 10 times larger than those of MNIST images, the objects in ImageNet images occupy more pixels, so a larger convolution window is needed to capture the objects.
- The convolution window shape in the second layer is reduced to 5×5, and then all use 3×3.
- In addition, after the first, second and fifth convolution layers, maximum pooling layers with a window shape of 3×3 and a stride of 2 are used. Moreover, the number of convolution channels used by AlexNet is also several tens of times larger than that in LeNet.
- Immediately following the last convolution layer are two fully connected layers with 4096 output units. These two huge fully connected layers bring nearly 1 GB of model parameters.

##### AlexNet vs LeNet

###### 1. Activation functions: Sigmoid -> ReLU

The gradient of the Sigmoid function approaches 0 when the absolute value of the input is large (gradient saturation). After multiple stacking, it will lead to gradient vanishing, making it almost impossible for the parameters in the deep layers of the model to be updated. The convergence is extremely slow and the accuracy upper limit is low.

ReLU has no gradient saturation problem and is faster in computation (avoids exponential operations), which can support the stable training of deep networks. This is the key for AlexNet to be able to "go deep".

##### 2. Pooling: AvgPool -> MaxPool

The `AvgPool2d` operation performs average smoothing on the features, which weakens the local strong responses. However, for classification tasks, it is necessary to retain the most discriminative features (such as edges and textures). Retaining the maximum value of each pooling window enhances the key features and achieves better classification results.

###### 3. Overlapping Pooling

LeNet uses non-overlapping pooling (pooling kernel size = stride, no overlap), which can compress features but is prone to losing local details. AlexNet uses overlapping pooling (pooling kernel size > stride), which reduces information loss by allowing adjacent pooling windows to share some pixels.

###### 4. Data Augmentation

The central idea of data Augmentation is: without adding any new labeled data, apply "random and reasonable transformations" to the existing training samples to generate diverse "fake training samples", enabling the model to learn more robust essential features (rather than the accidental details of the samples), ultimately improving generalization ability and preventing overfitting.

We apply following image transformations to FashionMNIST training samples:
- `RandomHorizontalFlip`: Horizontal flip (the flipping of clothes from left to right does not affect classification).
- `RandomCrop`: Random cropping (with padding to maintain size), simulating image offset.

The result of the baseline implementation is 
![baseline](figs/AlexNet/baseline.png)

##### Weight Initialization

Weight initialization refers to the process of setting initial values for all the learnable parameters in the network (mainly the weights W, and sometimes also the biases b). Default weight initialization may lead to slow convergence or poor performance of the model. So we use the **Kaiming Initialization**, designed for ReLU and its variants (such as LeakyReLU), which can accelerate convergence and make the training more stable.

##### Weight Decay

**Weight decay** is one of the most commonly used regularization techniques in deep learning. Its core function is to limit the size of model weights, thereby preventing the model from overfitting to the training data (especially noise or accidental details), and thereby enhancing its generalization ability. Its implementation is to apply penalty to the model weights -- add a term related to the weight magnitude to the training loss function, forcing the model to minimize the loss while also trying to keep the weight values as small as possible.

After our advancements, the result is 
![result](figs/AlexNet/result.png)

##### Feature Map

We can also the feature maps in the AlexNet. (We only show the feature maps from the first layer becasue there are too many chanels in the later layers.)

![Conv1](figs/AlexNet/Conv1.png)

The function of convolutional layer is same as the one of LeNet.

![ReLU1](figs/AlexNet/ReLU1.png)

Compared with the output of conv, a large number of background areas in the feature map turn black (suppressed), and only the activation response of the shoe area is retained after ReLU. This is the feature screening effect of ReLU: by suppressing negative responses, it highlights the effective feature areas, reduces the interference of irrelevant information, and enables subsequent layers to focus more on the core content of the image (the shoes).

![Pool1](figs/AlexNet/Pool1.png)

### 4 Conclusion

We implemented and compared convolutional architectures (LeNet and AlexNet) on Fashion‑MNIST, demonstrating that convolution, pooling, and modern training practices (ReLU, BatchNorm, SGD with momentum, and learning‑rate scheduling) yield substantially better accuracy than MLP baselines. Visualizing feature maps confirmed the expected hierarchical feature extraction (edges → local shapes → high‑level semantics), and architectural changes such as stacked 3×3 convolutions, increased channel width, and regularization improved robustness. For future work, explore deeper or pretrained networks, stronger data augmentation, and systematic hyperparameter tuning or ensembling to further boost performance.
