import torch
from torch import nn
import copy
import torch.nn.functional as F
import math


class Attention(nn.Module):
    def __init__(self):
        super(Attention, self).__init__()

    def forward(self, query, key, value, mask=None, dropout=None):
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, 1e-9)
        p_attn = F.softmax(scores, dim=-1)
        if dropout is not None:
            p_attn = dropout(p_attn)
        return torch.matmul(p_attn, value)


def attention(query, key, value, mask=None, dropout=None):
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, 1e-9)
    p_attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)

    return torch.matmul(p_attn, value), p_attn


def clones(module, N):
    
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class MultiHeadedAttention(nn.Module):
    def __init__(self, head, embedding_dim, dropout=0.1):
       
        super(MultiHeadedAttention, self).__init__()
        
        assert embedding_dim % head == 0
       
        self.d_k = embedding_dim // head
        self.embeding_dim = embedding_dim
        self.head = head
       
        self.linears = clones(nn.Linear(embedding_dim, embedding_dim), 4)
       
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        if mask is not None:
            
            mask = mask.squeeze(1)
       
        batch_size = query.size(0)
        
        query, key, value = \
            [model(x).view(batch_size, -1, self.head, self.d_k).transpose(1, 2) for model, x in
             zip(self.linears, (query, key, value))]

        
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)

       
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.head * self.d_k)
        
        return self.linears[-1](x)


class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        
        self.a2 = torch.nn.Parameter(torch.ones(features))
        self.b2 = torch.nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)

        return self.a2 * (x - mean) / (std + self.eps) + self.b2


class SublayerConnection(nn.Module):
    def __init__(self, size, dropout=0.1):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(p=dropout)
        self.size = size

    def forward(self, x, sublayer):
        
        return x + self.dropout(sublayer(self.norm(x)))


self_attn = MultiHeadedAttention(8, 4000)
attnlayer = lambda x: self_attn(x, x, x)
# connectnet = SublayerConnection(4000)


class ConvNet(nn.Module):
    def __init__(self, conv1, conv2, kernel1=1, kernel2=3, stride1=1, stride2=3):
        super(ConvNet, self).__init__()
        self.conv1_1 = nn.Conv1d(conv1, conv2, kernel_size=kernel1, stride=stride1)
        self.bat1 = nn.BatchNorm1d(conv2)
        self.conv2_2 = nn.Conv1d(conv2, conv2, kernel_size=kernel2, stride=stride2)
        self.bat2 = nn.BatchNorm1d(conv2)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2, stride=1)

    def forward(self, x, connectnet,attnlayer):
        x = self.conv1_1(x)
        x = self.bat1(x)
        x = self.relu(x)
        x = self.conv2_2(x)
        x = self.bat2(x)
        x = self.relu(x)
        x = connectnet(x,attnlayer)
        x = self.pool(x)
        return x, x.size(-1)

class Onecon(nn.Module):
    def __init__(self, head, d_model):
        super(Onecon, self).__init__()
        if d_model / head == 0:
            self.attn = MultiHeadedAttention(head, d_model)
        else:
            self.attn = Attention()
        self.connect = SublayerConnection(d_model)
        self.mattn = self.getattn(self.attn)

    def forward(self, x, convnet):
        return convnet(x, self.connect,self.mattn)

    def getattn(self, attn):
        attnlayer = lambda x: attn(x, x, x)
        return attnlayer

import copy
c = copy.deepcopy
class Downsampling(nn.Module):
    def __init__(self):
        super(Downsampling, self).__init__()
        self.onecon = Onecon(8, 1333)
        self.convnet = ConvNet(1, 16)

    def forward(self, x):
        x, d_model = self.onecon(x, self.convnet)
        # print(x.shape)  # torch.Size([4, 16, 1333])
        ontnet = Onecon(8, 444)
        convnet1 = ConvNet(16, 32)
        x2, d_model = ontnet(x, convnet1)
        # print(x2.shape)  # torch.Size([4, 32, 443])
        ontnet2 = Onecon(8, 147)
        convnet2 = ConvNet(32, 64)
        x3, d_model = ontnet2(x2, convnet2)  # torch.Size([4, 64, 147])

        return x3, x2, x

class Upsampling(nn.Module):
    def __init__(self,downsampling):
        super(Upsampling, self).__init__()
        self.downsampling = Downsampling()
        self.conv11 = nn.Conv1d(1,1,kernel_size=3,stride=1,padding=1)
        self.bat = nn.BatchNorm1d(1)

        self.multi = MultiHeadedAttention(8,4000)
        # firstupsampling
        self.conv1_1 = nn.Conv1d(64,64,kernel_size=1,stride=1)
        self.convt1 = nn.ConvTranspose1d(64,32,kernel_size=3,stride=3)
        self.conv1_2 = nn.Conv1d(32,32,kernel_size=1,stride=1,padding=2)

        # secondupsampling
        self.conv2_1 = nn.Conv1d(64,32,kernel_size=1,stride=1)
        self.convt2 = nn.ConvTranspose1d(32,32,kernel_size=3,stride=3)
        self.conv2_2 = nn.Conv1d(32,16,kernel_size=1,stride=1,padding=2)

        # thirdupsampling
        self.conv3_1 = nn.Conv1d(32,16,kernel_size=1,stride=1)
        self.convt3 = nn.ConvTranspose1d(16,16,kernel_size=3,stride=3)
        self.conv3_2 = nn.Conv1d(16,1,kernel_size=1,stride=1,padding=2)

        #
        self.lin1 = nn.Linear(3994,256)
        self.lin2 = nn.Linear(256,2)
        self.sig = nn.Sigmoid()
        self.bat1 = nn.BatchNorm1d(64)
        self.bat2 = nn.BatchNorm1d(32)
        self.bat3 = nn.BatchNorm1d(16)
        self.bat4 = nn.BatchNorm1d(1)
        self.relu = nn.ReLU()

    def forward(self,x):
        # x = self.conv11(x)
        # x = self.bat(x)
        # x = self.multi(x,x,x)
        x,b,a = self.downsampling(x)#b:torch.Size([4, 32, 443])   a:torch.Size([4, 16, 1332])
        x = self.conv1_1(x)
        x = self.bat1(x)
        x = self.relu(x)
        x = self.convt1(x)
        x = self.bat2(x)
        x = self.relu(x)
        x = self.conv1_2(x)
        x = self.bat2(x)
        x = self.relu(x)
        b,b_ = b.split((442, 1), dim=2)
        x = torch.concat([b, x], dim=1)
        x = self.conv2_1(x)
        x = self.bat2(x)
        x = self.relu(x)
        x = self.convt2(x)
        x = self.bat2(x)
        x = self.relu(x)
        x = self.conv2_2(x)
        x = self.bat3(x)
        x = self.relu(x)
        a,a_ = a.split((1330,2),dim=2)
        x = torch.concat([a,x],dim=1)
        x = self.conv3_1(x)
        x = self.bat3(x)
        x = self.relu(x)
        x = self.convt3(x)
        x = self.bat3(x)
        x = self.relu(x)
        x = self.conv3_2(x)
        x = self.bat4(x)
        x = self.relu(x)
        x = self.lin1(x)
        x = self.relu(x)
        x = self.lin2(x)
        x = self.relu(x)
        x = x.view(-1,2)
        return x

# downsampling = Downsampling()
# D = Upsampling(downsampling)
# x = torch.randn(4,1,4000)
# y = D(x)