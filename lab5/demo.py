from torchvision import models

model = models.googlenet(pretrained=True)
print(model)