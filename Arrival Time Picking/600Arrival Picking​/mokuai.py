import torch.nn as nn
import torch


class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, pad=False):
        super(ConvLayer, self).__init__()
        padding = (kernel_size - 1) // 2
        if pad:
            padding = 0
        self.conv1d = nn.Conv1d(in_channels=in_channels, out_channels=out_channels,
                                kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1d(x)
        x = self.relu(self.bn(x))
        return x


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        self.fc1 = nn.Conv1d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv1d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):  # x 的输入格式是：[batch_size, C, H, W]
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class BottleNeck(nn.Module):

    def __init__(self, in_channels, planes, kernel_size=3, stride=1, pad=False):
        super(BottleNeck, self).__init__()
        self.expansion = 2
        self.pad = pad
        # first
        self.conv1_1 = ConvLayer(in_channels, planes, 1, 1)
        self.conv2_1 = ConvLayer(planes, planes, kernel_size, stride=stride, pad=self.pad)
        self.conv3 = ConvLayer(planes, in_channels, 3, 2)

        # second
        self.conv1_2 = ConvLayer(in_channels, planes, 1, 1)
        self.conv2_2 = ConvLayer(planes, in_channels, kernel_size, 2, pad=self.pad)

        # third
        self.conv1_3 = ConvLayer(in_channels, in_channels, 3, 2, pad=self.pad)

        self.attn = ChannelAttention(in_channels, 16)
        self.conv = ConvLayer(in_channels * 3, in_channels * self.expansion, 1, 1)

    def forward(self, x):
        identity = x
        x1 = self.conv1_1(x)  # in_planes to planes
        x1 = self.conv2_1(x1)  # p2p but stride effects
        x1 = self.conv3(x1)  # planes to planes * expansion
        x2 = self.conv1_2(x)
        x2 = self.conv2_2(x)
        x3 = self.conv1_3(x)
        x = torch.concat([x1, x2, x3], dim=-2)
        x = self.attn(x)
        x = self.conv(x)
        return x


class Cov_Bottle(nn.Module):
    def __init__(self, inchannel):
        super(Cov_Bottle, self).__init__()

        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.conv1 = ConvLayer(inchannel, inchannel, 3, 2)

        self.conv2 = ConvLayer(inchannel, inchannel, 1, 1)
        self.conv2_2 = ConvLayer(inchannel, inchannel, 3, 1)
        self.conv2_3 = ConvLayer(inchannel, inchannel, 3, 2)

    def forward(self, x):
        x1 = self.pool(x)
        x2 = self.conv1(x)
        x3 = self.conv2(x)
        x3 = self.conv2_2(x3)
        x3 = self.conv2_3(x3)
        x = torch.concat([x1, x2, x3], dim=-2)

        return x


class MultCM(nn.Module):

    def __init__(self, in_channels, planes, kernel_size=3, stride=1):
        super(MultCM, self).__init__()
        self.expansion = 2
        # first
        self.conv1_1 = ConvLayer(in_channels, planes, 1, 1)
        self.conv2_1 = ConvLayer(planes, planes, kernel_size, stride=stride)
        self.conv3 = ConvLayer(planes, in_channels, 3, 1)

        # second
        self.conv1_2 = ConvLayer(in_channels, planes, 1, 1)
        self.conv2_2 = ConvLayer(planes, in_channels, kernel_size, 1)

        # third
        self.conv1_3 = ConvLayer(in_channels, in_channels, 1, 1)
        self.drop = nn.Dropout(p=0.1)

        self.conv = ConvLayer(in_channels * 3, in_channels, 1, 1)

    def forward(self, x):
        identity = x
        x1 = self.conv1_1(x)  # in_planes to planes
        x1 = self.conv2_1(x1)  # p2p but stride effects
        x1 = self.conv3(x1)  # planes to planes * expansion
        x2 = self.conv1_2(x)
        x2 = self.conv2_2(x)
        x3 = self.conv1_3(x)
        x1 = self.drop(x1)
        x2 = self.drop(x2)
        x3 = self.drop(x3)
        x = torch.concat([x1, x2, x3], dim=-2)
        x = self.conv(x)
        x = x + identity
        return x

#
# Net = MultCM(16, 16)
# x = torch.randn(4, 16, 4001)
# y = Net(x)
# print(y.shape)
