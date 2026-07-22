%%writefile VGG16.py

import torch as th
import torch.nn as nn

from vgg_network_prune import Network
from vgg_pruningmethod import PruningMethod


MODEL_PATH = "/kaggle/input/models/chinniiiii2345/vgg-16/other/default/1/cifar10_vgg_16_bn_93_96.pt"


class VGG16(nn.Module, Network, PruningMethod):

    def __init__(self, n_c, a_type):
        super(VGG16, self).__init__()

        self.a_type = a_type

        if a_type == 'relu':
            self.activation = nn.ReLU()
        elif a_type == 'tanh':
            self.activation = nn.Tanh()
        elif a_type == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif a_type == 'leaky_relu':
            self.activation = nn.LeakyReLU()

        self.layer1 = nn.Sequential(
            nn.Conv2d(3,64,3,padding=1),
            nn.BatchNorm2d(64),
            self.activation
        )

        self.layer2 = nn.Sequential(
            nn.Conv2d(64,64,3,padding=1),
            nn.BatchNorm2d(64),
            self.activation
        )

        self.layer3 = nn.Sequential(
            nn.Conv2d(64,128,3,padding=1),
            nn.BatchNorm2d(128),
            self.activation
        )

        self.layer4 = nn.Sequential(
            nn.Conv2d(128,128,3,padding=1),
            nn.BatchNorm2d(128),
            self.activation
        )

        self.layer5 = nn.Sequential(
            nn.Conv2d(128,256,3,padding=1),
            nn.BatchNorm2d(256),
            self.activation
        )

        self.layer6 = nn.Sequential(
            nn.Conv2d(256,256,3,padding=1),
            nn.BatchNorm2d(256),
            self.activation
        )

        self.layer7 = nn.Sequential(
            nn.Conv2d(256,256,3,padding=1),
            nn.BatchNorm2d(256),
            self.activation
        )

        self.layer8 = nn.Sequential(
            nn.Conv2d(256,512,3,padding=1),
            nn.BatchNorm2d(512),
            self.activation
        )

        self.layer9 = nn.Sequential(
            nn.Conv2d(512,512,3,padding=1),
            nn.BatchNorm2d(512),
            self.activation
        )

        self.layer10 = nn.Sequential(
            nn.Conv2d(512,512,3,padding=1),
            nn.BatchNorm2d(512),
            self.activation
        )

        self.layer11 = nn.Sequential(
            nn.Conv2d(512,512,3,padding=1),
            nn.BatchNorm2d(512),
            self.activation
        )

        self.layer12 = nn.Sequential(
            nn.Conv2d(512,512,3,padding=1),
            nn.BatchNorm2d(512),
            self.activation
        )

        self.layer13 = nn.Sequential(
            nn.Conv2d(512,512,3,padding=1),
            nn.BatchNorm2d(512),
            self.activation
        )

        self.fc1 = nn.Sequential(
            nn.Linear(512,512),
            nn.BatchNorm1d(512),
            self.activation
        )

        self.classifier = nn.Sequential(
            nn.Linear(512,n_c)
        )

        self.pool = nn.MaxPool2d(2,2)

        for m in self.modules():
            self.weight_init(m)

    def forward(self, x):

        x = self.pool(self.layer2(self.layer1(x)))
        x = self.pool(self.layer4(self.layer3(x)))
        x = self.pool(self.layer7(self.layer6(self.layer5(x))))
        x = self.pool(self.layer10(self.layer9(self.layer8(x))))
        x = self.layer13(self.layer12(self.layer11(x)))

        x = nn.AvgPool2d(2)(x)

        x = x.view(x.size(0), -1)

        x = self.fc1(x)

        x = self.classifier(x)

        return x