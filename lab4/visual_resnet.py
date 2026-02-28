import torch
import torchvision
import torchvision.transforms as transforms
from ResNet18 import ResNet18  


model = ResNet18()
model.load_state_dict(torch.load("ML_lab/lab4/resnet18.pth"))
model.eval()


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])


test_data = torchvision.datasets.CIFAR10('./data', train=False, transform=transform, download=True)
input_image, _ = test_data[1]  
input_image = input_image.unsqueeze(0) 


hook_outputs = {
    "main_path": [],  
    "shortcut": []   
}


def main_path_hook(module, input, output):
    hook_outputs["main_path"].append(output.detach())

def shortcut_hook(module, input, output):
    hook_outputs["shortcut"].append(output.detach())


for name, module in model.named_modules():
    if "BasicBlock" in str(type(module)): 
        module.bn2.register_forward_hook(main_path_hook)
        module.shortcut.register_forward_hook(shortcut_hook)


with torch.no_grad():
    _ = model(input_image)  


print(f"共捕获 {len(hook_outputs['main_path'])} 个BasicBlock的中间值\n")
for i in range(len(hook_outputs['main_path'])):
    print(f"第{i+1}个BasicBlock:")
    
    # 主通道输出分析
    main_tensor = hook_outputs["main_path"][i]
    main_mean = main_tensor.mean().item()  # 全局平均值（标量）
    # 按通道维度计算平均值（形状：[out_planes]）
    main_channel_mean = main_tensor.mean(dim=[0, 2, 3]).cpu().numpy()
    
    # 快捷连接输出分析
    shortcut_tensor = hook_outputs["shortcut"][i]
    shortcut_mean = shortcut_tensor.mean().item()  # 全局平均值（标量）
    # 按通道维度计算平均值（形状：[out_planes]）
    shortcut_channel_mean = shortcut_tensor.mean(dim=[0, 2, 3]).cpu().numpy()
    
    # 打印结果
    print(f"  主通道输出形状: {main_tensor.shape}")
    print(f"  主通道全局平均值: {main_mean:.6f}")
    print(f"  主通道按通道平均值（前3个通道）: {main_channel_mean[:3]}...")  # 只显示前3个通道
    # 可选：打印部分值（以第一个样本、前2个通道、2x2区域为例）
    print(f"  主通道部分值: {main_tensor[0, :2, :6, :6]}")  # 切片查看
    
    print(f"  快捷连接输出形状: {shortcut_tensor.shape}")
    print(f"  快捷连接全局平均值: {shortcut_mean:.6f}")
    print(f"  快捷连接按通道平均值（前3个通道）: {shortcut_channel_mean[:3]}...")  # 只显示前3个通道 
    print(f"  快捷连接部分值: {shortcut_tensor[0, :2, :6, :6]}")  # 切片查看
    print("-" * 50)