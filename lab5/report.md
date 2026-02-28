## Lab5 -- Machine Vision and Image Recognition

史沐凡
23307130075

### 1 ImageNet

![imagenet](figs/imagenet.png)

**ImageNet** is a large-scale image database specifically designed for the research of visual object recognition software. It contains over 14 million labeled images, covering more than 20,000 categories, with each category typically including hundreds to thousands of images. These images are sourced from the Internet and manually labeled, ensuring high quality and diversity of the data. The construction of ImageNet aims to provide a standardized dataset for research in the field of computer vision, helping researchers develop and evaluate new algorithms and technologies.

![ilsvrc](figs/ilsvrc.png)

One of the most notable contributions of ImageNet is the annual **ImageNet Large Scale Visual Recognition Challenge** (ILSVRC). This challenge attracts research teams from around the world, who use the ImageNet dataset to train and test their image classification and object detection models. Through this challenge, many groundbreaking algorithms and techniques have been proposed, significantly advancing the field of computer vision. ImageNet is not merely a dataset but also a platform that drives technological progress.

### 2 Transfer Learning

#### GoogleNet

![googlenet](figs/googlenet.png)

We use a new network architecture in this lab. **GoogLeNet** is a landmark convolutional neural network proposed by Google in 2014, winning the ImageNet Large Scale Visual Recognition Challenge (ILSVRC) that year. Its core innovation is the **Inception module**, which parallelizes convolutions of different kernel sizes and max-pooling to efficiently extract multi-scale features without excessive computational cost. It also introduces auxiliary classifiers to alleviate gradient vanishing during training and enhance generalization. With a deep architecture (22 layers) and optimized parameter usage, GoogLeNet achieved a record-low top-5 error rate on ImageNet, revolutionizing CNN design by demonstrating the power of multi-path feature extraction. It remains influential in transfer learning tasks for its strong feature representation capabilities.

#### Fine-tune

1. Pre-train a neural network model on the source dataset (such as the ImageNet dataset), which is the source model.
2. Create a new neural network model, which is the target model. It replicates all the model designs and parameters of the source model except for the output layer. We assume that these model parameters contain the knowledge learned from the source dataset, and this knowledge is also applicable to the target dataset. We also assume that the output layer of the source model is closely related to the labels of the source dataset, so it is not adopted in the target model.
3. Add an output layer with an output size equal to the number of categories in the target dataset to the target model, and randomly initialize the model parameters of this layer.
4. Train the target model on the target dataset (such as the chair dataset). The output layer will be trained from scratch, while the parameters of the other layers are obtained by parameter fine-tuning based on the source model.

When the target dataset is much smaller than the source dataset, fine-tuning can help improve the generalization ability of the model.

##### Freezing Parameters

```python
model = models.googlenet(pretrained=True)

# 冻结所有卷积层的参数(减少计算量)
for param in model.parameters():
    param.requires_grad = False

# 替换最后一层全连接层以适应新的分类任务
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, len(trainset.classes))

optimizer = optim.SGD(model.fc.parameters(), lr=0.001, momentum=0.9)
```

First, we load the model with the pretrained weights (`pretrained=True`). Then, we freeze the parameters of all convolutional layers through cutting off gradients (`requires_grad=False`), which means they will not be involved in the gradient calculation. Finally, we replace the "head" of the network, the fully connected layer, to the linear layer which output feature is the number of predicted classes of our task. We only pass `model.fc.parameters()` to the optimizer, so it will only update the parameter of fully connected layer, remaining the parameters of all previous layers unchanged.

![freeze](figs/freeze.png)

In above experiment, we only update the parameter of the fully connected layer. If we update the parameter of some convolutional layers, could the effect be better? So we made some other experiments.

First, we unfreezed the last convolutional module `inception5b` and obtained the following result:

![freeze1](figs/freeze1.png)

Then we unfreezed the `inception5a` and the result is:

![freeze2](figs/freeze2.png)

We could find that with the number of the unfreezed layers increasing, the prediction effect get better.

The benefit of this method is that it has less training cost and could be more quickly transferred to the new task. But because the parameters of the previous layers couldn't change to adapt to the new task, its predictive effect is not so good. 

##### Co-train

We can train the convolutional layer (feature extraction layer) and the fully connected layer together. It is usually necessary to set **different learning rates** for the two types of layers. The core principle is that the pre-trained convolutional layer should use a smaller learning rate, while the newly modified fully connected layer should use a larger learning rate. This is because the convolutional layer of the pre-trained model has already learned the general feature extraction ability, and a too large learning rate may destroy these useful features; while the fully connected layer is newly initialized (or modified), and it needs a larger learning rate to converge quickly.

The learning rate for different layers can be specified through the `param_groups` parameter of the optimizer.

```python
param_groups = [
    {
        'params': [p for name, p in model.named_parameters() if not name.startswith('fc.')],  
        'lr': 1e-4  
    },
    {
        'params': model.fc.parameters(), 
        'lr': 1e-3  
    }
]

optimizer = optim.SGD(param_groups, momentum=0.9)
```

We set the learning rate of the convolutional layer is 1/10 to 1/100 of that of the fully connected layer.

In this way, not only can the feature extraction ability of the pre-trained convolutional layers be utilized, but also the fully connected layers can quickly adapt to the new task, thereby improving the training efficiency and effectiveness.

![cotrain](figs/cotrain.png)

The result of co-train is obviously better, with only 15 training epochs.

### 3 Object Detection

**Object detection** is to locate and identify the targets we are interested in within the images or videos. The model has 2 outputs -- **location** and **category**. The location is represented by the **bounding box** of the object.

The model will firstly generate multiple bounding boxes of different sizes and aspect ratios centered on each pixel, which are called **anchor box**. Anchor boxes are labeled with two types of tags: one is the category of the target contained in the anchor box; the other is the offset of the real bounding box relative to the anchor box.

![anchor_box](figs/od/anchor_box.png)

There may be multiple anchor boxes marking the same object. So we need to remove duplicate boxes through **non-maximum supression**.

Object detection has two losses: one is the loss related to the category of anchor boxes, for which we can reuse the cross-entropy loss function that has been used in previous image classification problems; the other is the loss related to the offset of positive anchor boxes. Predicting the offset is a regression problem, but instead of using the squared loss introduced earlier, the L1 norm loss is used here, which is the absolute value of the difference between the predicted value and the true value.

#### SSD: Single Shot MultiBox Detector

![ssd](figs/od/ssd.png)

**Single Shot MultiBox Detector** (SSD) is a single-stage object detection model. It eliminates the need for region proposal steps (used in two-stage detectors like R-CNN), enabling end-to-end detection with high speed and competitive accuracy. Its core innovations include multi-scale feature maps (extracted from different CNN layers) for detecting objects of varying sizes, and prior boxes (predefined anchor boxes) with different aspect ratios to cover diverse object shapes. During inference, SSD directly predicts class probabilities and bounding box offsets for each prior box across all feature maps.

#### R-CNN: Region-based Convolutional Neural Network 

![rcnn](figs/od/rcnn.png)

**R-CNN** first selects several **proposal regions** from the image (such as anchor boxes, which is also a selection method) and labels their categories and bounding boxes (such as offsets). Then, it performs forward computation on each proposal region using a convolutional neural network to extract features. After that, we predict the category and bounding box for each proposal region based on its features.

##### Fast R-CNN

![fast_rcnn](figs/od/fast_rcnn.png)

Compared with R-CNN, the convolutional neural network used by **Fast R-CNN** to extract features takes the entire image as its input, rather than individual proposal regions. The region pooling layer for interest regions allows the output shape of each region to be directly specified.

##### Faster R-CNN

![faster_rcnn](figs/od/faster_rcnn.png)

Fast R-CNN usually requires generating a large number of proposal regions in the selective search process in order to obtain more accurate target detection results. **Faster R-CNN** proposes to replace the selective search with a **region proposal network**, thereby reducing the number of generated proposal regions and ensuring the accuracy of target detection.

##### Mask R-CNN

![mask_rcnn](figs/od/mask_rcnn.png)

If the training data also includes the pixel-level positions of each target on the image, then **Mask R-CNN** can effectively utilize these detailed annotation information to further improve the accuracy of target detection. Mask R-CNN has been modified based on Faster R-CNN.

### Conclusion

This lab demonstrated effective transfer learning on ImageNet-pretrained CNNs (e.g., GoogLeNet) by freezing early layers, replacing task-specific heads, and progressively unfreezing deeper modules or co-training with differential learning rates. These strategies improved convergence speed and generalization with limited target data, while object detection explorations (SSD and R‑CNN variants) highlighted the trade-offs between single- and two-stage pipelines in speed, accuracy, and proposal generation. Future work will focus on stronger augmentation, careful scheduler/regularization tuning, and leveraging modern detectors (e.g., YOLOv8, DETR) to further advance accuracy and efficiency.