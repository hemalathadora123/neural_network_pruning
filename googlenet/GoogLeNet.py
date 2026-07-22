%%writefile GoogLeNet.py

import torch
import torch.nn as nn

from googlenet_pruningMethod import PruningMethod
from googlenet_network_prune import Network


class GoogLeNet(PruningMethod, Network):

    def __init__(self, in_channels=3, num_clasess=10):
        super(GoogLeNet, self).__init__()

        self.pre_layers = nn.Sequential(
            nn.Conv2d(3, 192, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True)
        )

        self.inception_a3 = Inception_block(192,64,96,128,16,32,32)
        self.inception_b3 = Inception_block(256,128,128,192,32,96,64)

        self.maxpool3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.inception_a4 = Inception_block(480,192,96,208,16,48,64)
        self.inception_b4 = Inception_block(512,160,112,224,24,64,64)
        self.inception_c4 = Inception_block(512,128,128,256,24,64,64)
        self.inception_d4 = Inception_block(512,112,144,288,32,64,64)
        self.inception_e4 = Inception_block(528,256,160,320,32,128,128)

        self.maxpool4 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.inception_a5 = Inception_block(832,256,160,320,32,128,128)
        self.inception_b5 = Inception_block(832,384,192,384,48,128,128)

        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.dropout = nn.Dropout(p=0.4)

        self.linear = nn.Linear(1024, 10)

    def forward(self, x):

        x = self.pre_layers(x)

        x = self.inception_a3(x)
        x = self.inception_b3(x)
        x = self.maxpool3(x)

        x = self.inception_a4(x)
        x = self.inception_b4(x)
        x = self.inception_c4(x)
        x = self.inception_d4(x)
        x = self.inception_e4(x)
        x = self.maxpool4(x)

        x = self.inception_a5(x)
        x = self.inception_b5(x)

        x = self.avgpool(x)

        x = x.reshape(x.shape[0], -1)

        x = self.dropout(x)

        x = self.linear(x)

        return x


class Inception_block(nn.Module):

    def __init__(
        self,
        in_channels,
        out_1x1,
        red_3x3,
        out_3x3,
        red_5x5,
        out_5x5,
        out_1x1pool
    ):
        super().__init__()

        self.branch1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_1x1, kernel_size=1),
            nn.BatchNorm2d(out_1x1),
            nn.ReLU(inplace=True)
        )

        self.branch3x3 = nn.Sequential(
            nn.Conv2d(in_channels, red_3x3, kernel_size=1),
            nn.BatchNorm2d(red_3x3),
            nn.ReLU(inplace=True),

            nn.Conv2d(red_3x3, out_3x3, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_3x3),
            nn.ReLU(inplace=True)
        )

        self.branch5x5 = nn.Sequential(
            nn.Conv2d(in_channels, red_5x5, kernel_size=1),
            nn.BatchNorm2d(red_5x5),
            nn.ReLU(inplace=True),

            nn.Conv2d(red_5x5, out_5x5, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_5x5),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_5x5, out_5x5, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_5x5),
            nn.ReLU(inplace=True)
        )

        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),

            nn.Conv2d(in_channels, out_1x1pool, kernel_size=1),
            nn.BatchNorm2d(out_1x1pool),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return torch.cat([
            self.branch1x1(x),
            self.branch3x3(x),
            self.branch5x5(x),
            self.branch_pool(x)
        ], 1)


def count_flops(model, input_size=(1,3,32,32)):
    flops = 0

    def conv_hook(self, input, output):
        nonlocal flops

        batch_size = output.shape[0]
        out_h = output.shape[2]
        out_w = output.shape[3]

        kernel_ops = (
            self.kernel_size[0]
            * self.kernel_size[1]
            * self.in_channels
        )

        output_elements = (
            batch_size
            * self.out_channels
            * out_h
            * out_w
        )

        flops += kernel_ops * output_elements

    def linear_hook(self, input, output):
        nonlocal flops
        flops += self.in_features * self.out_features

    hooks = []

    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            hooks.append(layer.register_forward_hook(conv_hook))

        elif isinstance(layer, nn.Linear):
            hooks.append(layer.register_forward_hook(linear_hook))

    dummy = torch.randn(*input_size).cuda()
    model(dummy)

    for h in hooks:
        h.remove()

    return flops