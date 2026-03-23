import torch.nn as nn
import torch
import torch.nn.functional as F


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

class GRUConvCell(nn.Module):

    def __init__(self, input_channel, output_channel):
        super(GRUConvCell, self).__init__()

        # filters used for gates
        gru_input_channel = input_channel + output_channel
        self.output_channel = output_channel

        self.gate_conv = ConvLayer(gru_input_channel, output_channel * 2, kernel_size=3)
        self.reset_gate_norm = nn.GroupNorm(1, output_channel, 1e-6, True)
        self.update_gate_norm = nn.GroupNorm(1, output_channel, 1e-6, True)

        # filters used for outputs
        self.output_conv = ConvLayer(gru_input_channel, output_channel, kernel_size=3)
        self.output_norm = nn.GroupNorm(1, output_channel, 1e-6, True)

        self.activation = nn.Tanh()

    
    def gates(self, x, h):
        # x = N x C x H
        # h = N x C x H

        # c = N x C*2 x H
        c = torch.cat((x, h), dim=1)
        f = self.gate_conv(c)

        # r = reset gate, u = update gate
        # both are N x O x H x W
        C = f.shape[1]
        r, u = torch.split(f, C // 2, 1)

        rn = self.reset_gate_norm(r)
        un = self.update_gate_norm(u)
        rns = torch.sigmoid(rn)
        uns = torch.sigmoid(un)
        return rns, uns

    
    def output(self, x, h, r, u):
        f = torch.cat((x, r * h), dim=1)
        o = self.output_conv(f)
        on = self.output_norm(o)
        return on

    def forward(self, x, h=None):
        N, C, H = x.shape
        HC = self.output_channel
        if (h is None):
            h = torch.zeros((N, HC, H), dtype=torch.float, device=x.device)
        r, u = self.gates(x, h)
        o = self.output(x, h, r, u)
        y = self.activation(o)
        
        return y,u * h + (1 - u) * y

# net = GRUConvCell(1,1)
# x = torch.randn(4,1,4001)
# y,n = net(x)
# total = sum([param.nelement() for param in net.parameters()])
# print(total)
# print(y.shape)
# print(n.shape)

class ConvGRU(nn.Module):
    def __init__(self):
        super(ConvGRU, self).__init__()
        self.feat_extract = nn.ModuleList([GRUConvCell(1,1),
                                           GRUConvCell(1, 1),
                                           GRUConvCell(1, 1),
                                           GRUConvCell(1, 1),
                                           GRUConvCell(1, 1)
                                           ,GRUConvCell(1,1)

        ])
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=9, stride=3,
                               padding=4)
        self.covb1 = Cov_Bottle(32)
        self.conv2 = nn.Conv1d(96,64,kernel_size=7,stride=1,padding=3)
        self.covb2 = Cov_Bottle(64)
        self.conv3 = nn.Conv1d(192,128,kernel_size=7,stride=1,padding=3)
        self.covb3 = Cov_Bottle(128)
        self.GLBPooling = nn.AdaptiveAvgPool1d(1)
        self.lin1 = nn.Linear(384,128)
        self.bat = nn.BatchNorm1d(128)
        self.lin = nn.Linear(128,2)
    def forward(self,x):
        x = torch.split(x,1,dim=1)
        y,n = self.feat_extract[0](x[0])
        y,n = self.feat_extract[1](x[1],n)
        y, n = self.feat_extract[2](x[2], n)
        y, n = self.feat_extract[3](x[3], n)
        y, n = self.feat_extract[4](x[4], n)
        y, n = self.feat_extract[5](x[5], n)
        y = self.conv1(y)
        y = self.covb1(y)
        y = self.conv2(y)
        y = self.covb2(y)
        y = self.conv3(y)
        y = self.covb3(y)
        y = self.GLBPooling(y).view(y.size(0),-1)
        y  = self.lin1(y)
        y = self.bat(y)
        y = self.lin(y)
        return y


Net = ConvGRU()
#
# x = torch.randn(4,6,4001)
# y = Net(x)
# print(y.shape)

# 0.9614285714285714
# test loss :  0.12332653999328613
# train loss :  0.02179586887359619

from prettytable import PrettyTable
#
# def count_parameters(model):
#   table = PrettyTable(["Modules", "Parameters"])
#   total_params = 0
#   for name, parameter in model.named_parameters():
#       if not parameter.requires_grad: continue
#       params = parameter.numel()
#       table.add_row([name, params])
#       total_params+=params
#   print(table)
#   print(f"Total Trainable Params: {total_params}")
#   return total_params
# count_parameters(Net)