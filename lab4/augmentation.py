import torch
import torchvision.transforms.v2 as transforms
from torchvision.io import read_image
import matplotlib.pyplot as plt
import numpy as np  


torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def plot_images(original, augmented, title):
    """
    original: 原图张量 (C, H, W)
    augmented: 增强后的张量 (C, H, W)
    title: 子图标题
    """
    # 转换为(H, W, C)格式，且从CPU张量转numpy（方便matplotlib显示）
    original_np = original.cpu().permute(1, 2, 0).numpy()
    augmented_np = augmented.cpu().permute(1, 2, 0).numpy()
    
    # 确保数值范围在[0,1]（避免显示异常）
    original_np = np.clip(original_np, 0, 1)
    augmented_np = np.clip(augmented_np, 0, 1)
    
    # 绘图
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(original_np)
    axes[0].set_title("Original")
    axes[0].axis("off")
    
    axes[1].imshow(augmented_np)
    axes[1].set_title(f"Augmented: {title}")
    axes[1].axis("off")
    
    plt.tight_layout()
    plt.show()


original_img = read_image("ML_lab/lab4/figs/cifar10/sample.jpg").float() / 255.0  # 归一化到[0,1]
original_img = original_img.to(device)
height = original_img.shape[1]
width = original_img.shape[2]
print(f"测试图像维度：{original_img.shape} (C, H, W) → {original_img.shape[0]}通道, {original_img.shape[1]}×{original_img.shape[2]}")


# 1. 水平翻转
Hflip_transform = transforms.RandomHorizontalFlip(p=1.0)
Hflipped_img = Hflip_transform(original_img)
plot_images(original_img, Hflipped_img, "Flip (Horizontal)")


# 2. 垂直翻转
Vflip_transform = transforms.RandomVerticalFlip(p=1.0)
Vflipped_img = Vflip_transform(original_img)
plot_images(original_img, Vflipped_img, "Flip (Vertical)")


# 3. 随机裁剪
crop_transform = transforms.RandomResizedCrop(size=(height, width), scale=(0.8, 0.8), ratio=(width/height, width/height))  # 裁剪80%区域并缩放到原尺寸
cropped_img = crop_transform(original_img)
plot_images(original_img, cropped_img, "Crop (RandomResized)")


# 4. 高斯模糊
gaussian_blur = transforms.GaussianBlur(kernel_size=15, sigma=(5.0, 5.0))
blurred_gaussian = gaussian_blur(original_img)
plot_images(original_img, blurred_gaussian, "Blur (Gaussian)")


# 5. 仿射变换：旋转30° + 平移10% + 缩放0.9倍
affine_transform = transforms.RandomAffine(
    degrees=30,            # 旋转角度
    translate=(0.1, 0.1),  # 水平/垂直平移比例（[-0.1, 0.1]）
    scale=(0.9, 0.9),      # 缩放比例
    fill=0.5               # 填充色（灰色）
)
affine_img = affine_transform(original_img)
plot_images(original_img, affine_img, "Rotate(30°) + Translate(10%) + Scale(0.9)")


# 6. Color Jitter（颜色抖动）
color_transform = transforms.ColorJitter(
    hue=(-0.1, 0.1),        # 色调偏移（范围[-0.1, 0.1]）
    saturation=(0.5, 1.8),  # 饱和度缩放（范围[0.5, 1.8]）
    brightness=(0.7, 1.4),  # 亮度缩放（范围[0.7, 1.4]）
    contrast=(0.6, 1.9)     # 对比度缩放（范围[0.6, 1.9]）
)
color_jittered_img = color_transform(original_img)
plot_images(original_img, color_jittered_img, "Color Jitter")


# 7. 均匀噪声
def add_uniform_noise(img, noise_level=0.1):
    noise = torch.rand_like(img) * noise_level
    return img + noise

uniform_noise_img = add_uniform_noise(original_img)
plot_images(original_img, uniform_noise_img, "Uniform Noise")


# 8. Gradient（梯度效果）
def add_gradient(img, direction="horizontal"):
    """添加水平/垂直梯度"""
    c, h, w = img.shape
    # 生成梯度矩阵
    if direction == "horizontal":
        grad = torch.linspace(0, 1, w).repeat(h, 1).unsqueeze(0).repeat(c, 1, 1).to(device)
    else:
        grad = torch.linspace(0, 1, h).repeat(w, 1).t().unsqueeze(0).repeat(c, 1, 1).to(device)
    # 叠加梯度（保留原图细节）
    grad_img = img * (1 - grad) + grad * 1.0  # 梯度从黑到白
    return grad_img

Hgradient_img = add_gradient(original_img, direction="horizontal")
plot_images(original_img, Hgradient_img, "Gradient (Horizontal)")

Vgradient_img = add_gradient(original_img, direction="vertical")
plot_images(original_img, Vgradient_img, "Gradient (Vertical)")