import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, dilation=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size,
                                   stride=stride, padding=padding,
                                   dilation=dilation, groups=in_ch, bias=False)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return F.silu(x)


# Baseline Network
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 32, 3, stride=1, padding=1)
        self.b1 = nn.BatchNorm2d(32)

        # C2 mandatory depthwise separable conv
        self.c2 = DepthwiseSeparableConv(32, 40, stride=1, padding=1)

        # C3 downsample
        self.c3 = nn.Conv2d(40, 64, 3, stride=2, padding=1)
        self.b3 = nn.BatchNorm2d(64)

        # C4 dilated conv (dilation=8, stride=1) — padding must equal dilation
        self.c4 = nn.Conv2d(64, 72, 3, stride=1, padding=8, dilation=8)
        self.b4 = nn.BatchNorm2d(72)

        # C5 downsamples after dilated conv
        self.c5 = nn.Conv2d(72, 72, 3, stride=2, padding=1)
        self.b5 = nn.BatchNorm2d(72)
        self.c6 = nn.Conv2d(72, 72, 3, stride=2, padding=1)
        self.b6 = nn.BatchNorm2d(72)

        # GAP + classifier
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(72, 10)

    def forward(self, x):
        x = F.silu(self.b1(self.c1(x)))
        x = self.c2(x)                          # depthwise separable
        x = F.silu(self.b3(self.c3(x)))
        x = F.silu(self.b4(self.c4(x)))         # dilated conv
        x = F.silu(self.b5(self.c5(x)))
        x = F.silu(self.b6(self.c6(x)))
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x
