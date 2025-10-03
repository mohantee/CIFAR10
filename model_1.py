import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        # Based on the actual working notebook architecture
        # Conv2d-1: 3 -> 32, kernel=3, stride=1, padding=1
        self.c1 = nn.Conv2d(3, 32, 3, stride=1, padding=1)
        self.b1 = nn.BatchNorm2d(32)
        
        # Conv2d-4: 32 -> 64, kernel=3, stride=1, padding=1
        self.c2 = nn.Conv2d(32, 64, 3, stride=1, padding=1)
        self.b2 = nn.BatchNorm2d(64)
        self.p1 = nn.MaxPool2d(2, 2)
        
        # Conv2d-8: 64 -> 128, kernel=3, stride=1, padding=1
        self.c3 = nn.Conv2d(64, 128, 3, stride=1, padding=1)
        self.b3 = nn.BatchNorm2d(128)
        self.p2 = nn.MaxPool2d(2, 2)
        
        # Conv2d-12: 128 -> 256, kernel=3, stride=1, padding=1
        self.c4 = nn.Conv2d(128, 256, 3, stride=1, padding=1)
        self.b4 = nn.BatchNorm2d(256)
        self.p3 = nn.MaxPool2d(2, 2)
        
        # Global average pooling and classifier
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, 10)
        
    def forward(self, x):
        # First block: 32x32 -> 16x16
        x = F.relu(self.b1(self.c1(x)))  # 32x32x32
        x = F.relu(self.b2(self.c2(x)))  # 32x32x64
        x = self.p1(x)                   # 16x16x64
        
        # Second block: 16x16 -> 8x8
        x = F.relu(self.b3(self.c3(x)))  # 16x16x128
        x = self.p2(x)                   # 8x8x128
        
        # Third block: 8x8 -> 4x4
        x = F.relu(self.b4(self.c4(x)))  # 8x8x256
        x = self.p3(x)                   # 4x4x256
        
        # Global average pooling and classifier
        x = self.global_pool(x)          # 1x1x256
        x = x.view(x.size(0), -1)        # 256
        x = self.fc(x)                   # 10
        
        return x