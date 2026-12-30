import torch.nn as nn
from torchvision import models, transforms as T

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
eval_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])
train_tf = T.Compose([
    T.RandomResizedCrop(224, scale=(0.7, 1.0)), T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(), T.RandomRotation(25),
    T.ColorJitter(0.3, 0.3, 0.2), T.ToTensor(), T.Normalize(MEAN, STD)])

class BaselineCNN(nn.Module):
    def __init__(self, n):
        super().__init__()
        layers, c = [], 3
        for out in (32, 64, 128, 256):
            layers += [nn.Conv2d(c, out, 3, padding=1), nn.BatchNorm2d(out),
                       nn.ReLU(), nn.MaxPool2d(2)]
            c = out
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(c, n)

    def forward(self, x):
        return self.classifier(self.avgpool(self.features(x)).flatten(1))

def build_model(arch, n, pretrained=False):
    if arch == "baseline":
        return BaselineCNN(n)
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    m = models.efficientnet_b0(weights=weights)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    return m
