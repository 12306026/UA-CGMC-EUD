import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
import math
from mokuai import Cov_Bottle, MultCM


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


class Downfirst(nn.Module):
    def __init__(self, inchannel):
        super(Downfirst, self).__init__()
        self.pool = nn.MaxPool1d(3, 2, 1)
        self.conv = ConvLayer(inchannel, inchannel, 3, 2)

    def forward(self, x):
        x1 = self.pool(x)
        x2 = self.conv(x)
        x = torch.concat([x1, x2], dim=-2)
        return x


# Net = Downfirst(64)
# x = torch.randn(10, 64, 4001)
# y = Net(x)
# print(y.shape)


class SubLayerConnection(nn.Module):
    def __init__(self, norm, size):
        super(SubLayerConnection, self).__init__()
        self.norm = norm(size)

    def forward(self, x, sublayer):
        #         return x + sublayer(self.norm(x)) #post l
        return F.relu(self.norm(x + sublayer(x)))  # pre l


def clones(module, n):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


# self.encoder = EncoderLayer(self.inplanes, 7, 2)
class EncoderLayer(nn.Module):
    def __init__(self, size):
        super(EncoderLayer, self).__init__()
        self.attn = SteppedMultiheadedSelfAttention(5, 4, 128, 250)
        self.conv = ConvLayer(128, 128, 7, 1)
        self.sublayers = [SubLayerConnection(nn.LayerNorm, size), SubLayerConnection(nn.BatchNorm1d, size)]

    def forward(self, x):
        x = x.transpose(-2, -1)
        x = self.sublayers[0](x, lambda x: self.attn(x, x, x))  # 把三个参数的函数转变为一个参数的函数
        x = x.transpose(-2, -1)  # contiguous?
        return self.sublayers[1](x, self.conv)


class InnerAttention(nn.Module):
    def __init__(self, length):
        super(InnerAttention, self).__init__()
        self.linears = clones(nn.Linear(length, length), 2)
        self.bn = nn.BatchNorm1d(length)

    def forward(self, x):  # x.shape = (b,len,d)
        identity = x
        #         print(x.shape)
        x = torch.mean(x, dim=-1, keepdim=False)  # x.shape = (b,len)
        #         print(x.shape)
        x = F.tanh(self.bn(self.linears[0](x)))
        # len太长用softmax好吗 一段100的话
        attn_distrib = torch.softmax(self.linears[1](x), dim=-1)  # attn_distrib.shape = (b,l)
        # 只加权了，没求和
        #         print(attn_distrib.shape)
        out = attn_distrib.unsqueeze(-1) * identity

        return out, attn_distrib


class SteppedMultiheadedSelfAttention(nn.Module):
    def __init__(self, num_block, num_head, d_model, length):
        super(SteppedMultiheadedSelfAttention, self).__init__()
        assert length % num_block == 0
        assert d_model % num_head == 0
        self.h = num_head
        self.d_k = d_model // self.h
        self.num_block = num_block
        self.self_attn_linears = clones(nn.Linear(d_model, d_model), 8)
        
        self.inner_attn = InnerAttention(length // num_block)

        self.ff_output = nn.Linear(d_model, d_model)

    def forward(self, query, key, value):
        # blocks is a tuple with tensors ,each shape is b,len/numblock,d
        # x.shape = (b,len,d) or multihead (b,h,len,d)
        nbatches = key.size(0)
        q = self.self_attn_linears[0](query).view(nbatches, -1, self.h, self.d_k)  # b,len,d
        k = self.self_attn_linears[1](key).view(nbatches, -1, self.h, self.d_k)
        v = self.self_attn_linears[2](value).view(nbatches, -1, self.h, self.d_k)
        q_tuple = q.chunk(self.num_block, dim=1)
        k_tuple = k.chunk(self.num_block, dim=1)
        v_tuple = v.chunk(self.num_block, dim=1)
        attn_list = []
        inner_attn_list = []
        for i in range(self.num_block):
            # transpose shape -> b,h,len/numblock,d_z
            results = \
                self._attention(q_tuple[i].transpose(1, 2), k_tuple[i].transpose(1, 2), v_tuple[i].transpose(1, 2))[0]
            # "Concat" using a view
            results = results.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
            results = self.self_attn_linears[3](results)
            attn_list.append(results)
            inner_attn_list.append(torch.sum(self.inner_attn(attn_list[i])[0], dim=-2, keepdim=False))
        # intergrate each block as a item,stack them as a seq,shape = (b,numblock,d)
        interg_seq = torch.stack(inner_attn_list, dim=-2)  # revert the shape to b,numblock,d
        qi = self.self_attn_linears[4](interg_seq).view(nbatches, self.num_block, self.h, self.d_k).transpose(1, 2)
        ki = self.self_attn_linears[5](interg_seq).view(nbatches, self.num_block, self.h, self.d_k).transpose(1, 2)
        vi = self.self_attn_linears[6](interg_seq).view(nbatches, self.num_block, self.h, self.d_k).transpose(1, 2)
        interg_seq = self._attention(qi, ki, vi)[0].transpose(1, 2).contiguous().view(nbatches,
                                                                                      self.num_block,
                                                                                      self.h * self.d_k)
        interg_seq = self.self_attn_linears[7](interg_seq)
        # update attn_list by adding a intergrating value to each item in attn_list
        for i in range(self.num_block):
            attn_list[i] = interg_seq[:, i, :].unsqueeze(-2) + attn_list[i]
        
        return self.ff_output(torch.cat(attn_list, dim=-2))

    def _attention(self, query, key, value):
        "Compute the scaled dot product attention distribution"
        """ query.shape = (b,len,dz) key value have the same
            attention distribution shape = (b,len,len) 两两项对应求attention
            q mm kT
        """
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        attn_distrib = torch.softmax(scores, dim=-1)
        return torch.matmul(attn_distrib, value), attn_distrib


class DSWG(nn.Module):
    def __init__(self):
        super(DSWG, self).__init__()
        self.conv1 = ConvLayer(1, 32, 15, 1)
        self.donw1 = Downfirst(32)
        self.donw2 = Cov_Bottle(64)
        self.conv2 = ConvLayer(192, 128, 1, 1)
        self.pool = nn.MaxPool1d(2, 2)
        self.Encoder = EncoderLayer(128)
        self.multcm = MultCM(128, 128)
        self.upsample1 = nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1)
        #         self.score1 = nn.Conv1d(self.inplanes, 128,kernel_size=1,stride=1)
        self.upsample2 = nn.ConvTranspose1d(64, 64, kernel_size=8, stride=2,
                                            padding=3)  # 原来upsample都是4 2 1/823
        self.score2 = nn.Conv1d(64, 32, kernel_size=1, stride=1)
        self.upsample3 = nn.ConvTranspose1d(32, 32, kernel_size=8, stride=2, padding=3
                                            , output_padding=0)  # 4000+outputpadding
        self.score3 = nn.Conv1d(32, 1, 1, 1)
        self.relu = nn.ReLU()
        self.soft = nn.LogSoftmax(dim=-1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.donw1(x)  # torch.Size([10, 64, 600])
        x = self.donw2(x)  # torch.Size([10, 192, 300])
        x = self.conv2(x)  # torch.Size([10, 128, 300])
        x = self.pool(x)   # torch.Size([10, 128, 150])
        x = self.Encoder(x)  # torch.Size([10, 256, 500])
        x = self.multcm(x)
        x = self.upsample1(x)
        x = self.upsample2(x)
        x = self.score2(x)
        x = self.upsample3(x)
        x = self.score3(x)
        # x = self.soft(x) # 0.0001 5，15 0.5
        return x
# 678961
#
# Net = DSWG()
# x = torch.randn(10, 1, 2000)
# y = Net(x)
# print(y.shape)
# total = sum([param.nelement() for param in Net.parameters()])
#
# print(total)