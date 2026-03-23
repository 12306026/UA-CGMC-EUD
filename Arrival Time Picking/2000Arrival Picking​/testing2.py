
import pandas as pd

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from Net2 import DSWG
import random

i = 1300  # 0.89 0.89 0.96 0.99 0.76 0.99 0.92 0.9 0.9 0.96 0.95 0.92
num = 204
plt.rcParams['font.family'] = 'Microsoft YaHei'
data = pd.read_csv(r"C:\Users\Administrator\Desktop/data.csv", header=None).values
label = pd.read_csv(r"C:\Users\Administrator\Desktop/label.csv", header=None).values
data_values = data[i:i + num, ].reshape(num, 1, -1)
data_values = torch.tensor(data_values).float()
label_values = label[i:i + num,].reshape(num, 1, -1)
label_values = torch.tensor(label_values).float()
model = DSWG()
model.load_state_dict(torch.load('best.pkl'))
model.eval()
test_out = model(data_values)

def accuracy(test_out,label):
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
    return accuracy
print(accuracy(test_out,label_values))