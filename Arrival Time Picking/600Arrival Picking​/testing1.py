import pandas as pd
import torch.utils.data as Data
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from Net2 import DSWG
import random

i = 1300  # 0.89 0.89 0.96 0.99 0.76 0.99 0.92 0.9 0.9 0.96 0.95 0.92
num = 177
plt.rcParams['font.family'] = 'Microsoft YaHei'
data = pd.read_csv(r"C:\Users\Administrator\Desktop/data_new1.csv", header=None).values
label = pd.read_csv(r"C:\Users\Administrator\Desktop/label_new1.csv", header=None).values
data_values = data[i:i + num, ].reshape(num, 1, -1)
data_values = torch.tensor(data_values).float()
label_values = label[i:i + num, ].reshape(num, 1, -1)
label_values = torch.tensor(label_values).float()
model = DSWG()
model.load_state_dict(torch.load('best.pkl'))
with torch.no_grad():
    test_out = model(data_values)


def accuracy(test_out, label):
    index1 = torch.argmax(test_out, dim=2)
    label = torch.tensor(label)
    index2 = torch.argmax(label, dim=2)
    a = index1 - index2
    print(a)
    b = torch.where(abs(a) < 10, 1, 0)
    c = torch.ones(b.shape)
    number = torch.eq(b, c).float().sum().item()
    total = len(b)
    accuracy = number / total
    d = torch.sum(abs(a))
    d = d / total
    return accuracy, d


# (0.7796610169491526, tensor(13.9492))

print(accuracy(test_out, label_values))
