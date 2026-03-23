import torch
from data import test_date


def accuracy(test_out,label):
    index1 = torch.argmax(test_out, dim=2)
    label = torch.tensor(label)
    index2 = torch.argmax(label, dim=2)
    a = index1 - index2
    b = torch.where(abs(a) < 20, 1, 0)
    c = torch.ones(b.shape)
    number = torch.eq(b, c).float().sum().item()
    total = len(b)
    accuracy = number / total
    return accuracy

# test_data, test_label = test_date('D:\Arrival Detection/Regression_data.csv',
#                                   'D:\Arrival Detection/heatmaps.csv')
#
# a = accuracy(test_label[0],test_label[0])
# print(a)
