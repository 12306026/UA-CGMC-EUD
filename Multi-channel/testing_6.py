from ConvGRU import ConvGRU
import pandas as pd
import torch.utils.data as Data
from openpyxl import Workbook
import torch.nn as nn
from prc import *

# data = pd.read_csv('D:\data/data.csv', index_col=0)
# data = data.values[:,4:].reshape(-1,6,4001)
# label = pd.read_csv('D:\data/label.csv', index_col=0).values.reshape(-1)
data = pd.read_csv('D:\Signal Identification\six channel data/data.csv', index_col=0).values.reshape(-1, 6, 4001)
label = pd.read_csv('D:\Signal Identification\six channel data/label.csv', index_col=0).values.reshape(-1)
# #
test_data_tensor = torch.Tensor(data[480:])
test_label_tensor = torch.LongTensor(label[480:])
#
model = ConvGRU()
model.load_state_dict(torch.load('six.pkl'))
# model.eval()
loss_func = nn.CrossEntropyLoss()

test_accuracy = 0
test_loss = 0
test_recall = 0
test_f1 = 0
test_precision = 0

from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np

with torch.no_grad():

        # step = a
    test_out = model(test_data_tensor)
    test_loss += loss_func(test_out, test_label_tensor)
    prediction = torch.max(torch.softmax(test_out, 1), 1)[1]
    a, b, c, d = evaluation(test_label_tensor, prediction)
    test_accuracy += a  # ((prediction == test_target_lst[k]).sum().item() / float(len(test_target_lst[k])))
    y_true = test_label_tensor
    y_pred = prediction
    test_precision += precision_score(y_true, y_pred, average='binary')
    test_recall += recall_score(y_true, y_pred, average='binary')
    test_f1 += f1_score(y_true, y_pred, average='binary')

print('single-channel model : test loss:', test_loss, "||", "test accuracy:", test_accuracy, 'test_recall', test_recall,
      'test_f1', test_f1, 'test_precision', test_precision)

# test accuracy: 0.9992492492492493 test_recall 0.9984544049459042 test_f1 0.9992266047950503 test_precision 1.0