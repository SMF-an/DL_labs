import torch
import torchvision
from torchvision.transforms import transforms
from AlexNet import AlexNet
import matplotlib.pyplot as plt
import numpy as np


# Load the trained model
model = AlexNet()
model.load_state_dict(torch.load('ML_lab/lab3/alexnet.pth'))
model.eval()

# Load a sample image from the test dataset
transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

test_data = torchvision.datasets.FashionMNIST('./data', train=False, transform=transform, download=True)

input_image, _ = test_data[0]  
# plt.imshow(input_image.numpy().squeeze(), cmap='gray')
# plt.axis('off')
# plt.title('Input Image')
# plt.show()
input_image = input_image.unsqueeze(0) 

layer_outputs = []

def hook_fn(module, input, output):
    layer_outputs.append(output.detach())

hooks = []
for layer in model.features:
    hook = layer.register_forward_hook(hook_fn)
    hooks.append(hook)

with torch.no_grad():
    output = model(input_image)

for hook in hooks:
    hook.remove()


def visualize_all_feature_maps(layer_outputs, input_image):
    
    conv_pool_layers = [0, 2, 3]  # Conv1, Sigmoid1, Pool1
    
    for layer_idx in conv_pool_layers:
        if layer_idx < len(layer_outputs):
            output = layer_outputs[layer_idx]
            
            if len(output.shape) == 4:
                feature_maps = output[0] 
                num_channels = feature_maps.shape[0]

                cols = 8  # 
                rows = (num_channels + cols - 1) // cols

                fig, axes = plt.subplots(rows, cols, figsize=(15, 2 * rows))
                fig.suptitle(f'Layer {layer_idx+1} - {type(model.features[layer_idx]).__name__}\n'
                           f'Output Shape: {tuple(output.shape)}', fontsize=16, y=1.02)

                if rows == 1 and cols == 1:
                    axes = np.array([[axes]])
                elif rows == 1:
                    axes = axes.reshape(1, -1)
                elif cols == 1:
                    axes = axes.reshape(-1, 1)

                for i in range(num_channels):
                    row = i // cols
                    col = i % cols
                    
                    ax = axes[row, col]

                    feature_map = feature_maps[i].numpy()

                    vmin, vmax = np.percentile(feature_map, [1, 99]) 
                    im = ax.imshow(feature_map, cmap='gray', vmin=vmin, vmax=vmax)
                    ax.set_title(f'Ch {i}\n')
                    ax.axis('off')

                for i in range(num_channels, rows * cols):
                    row = i // cols
                    col = i % cols
                    axes[row, col].axis('off')
                
                plt.tight_layout()
                plt.show()


visualize_all_feature_maps(layer_outputs, input_image)


def print_layer_statistics(layer_outputs):

    print("\n各层输出统计信息:")
    print("-" * 50)
    for i, output in enumerate(layer_outputs):
        if len(output.shape) == 4: 
            print(f"Layer {i+1} ({type(model.net[i]).__name__}):")
            print(f"  形状: {tuple(output.shape)}")
            print(f"  最小值: {output.min().item():.4f}")
            print(f"  最大值: {output.max().item():.4f}")
            print(f"  均值: {output.mean().item():.4f}")
            print(f"  标准差: {output.std().item():.4f}")
            print()


# print_layer_statistics(layer_outputs)