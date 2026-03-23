from Net import *
import pandas as pd
import torch.utils.data as Data
from openpyxl import Workbook
from data import *
from prc import *


def dataloader(path):
    BATCH_SIZE = 64
    data = pd.read_csv(path, index_col=0).values
    data_values = data[:, :-1]
    label_values = data[:, -1]
    train_data = torch.Tensor(data_values).requires_grad_(True).reshape((-1, 1, 4001))
    test_data = torch.LongTensor(label_values)
    dataloader = Data.DataLoader(Data.TensorDataset(train_data, test_data), batch_size=BATCH_SIZE, shuffle=True)
    return dataloader


def test_date(path):
    data = data = pd.read_csv(path, index_col=0).values
    test_values = data[:, :-1]
    test_labels = data[:, -1]
    test_data_lst = [torch.Tensor(test_values[:700]).reshape((-1, 1, 4001)),
                     torch.Tensor(test_values[700:1400]).reshape((-1, 1, 4001)),
                     torch.Tensor(test_values[1400:]).reshape((-1, 1, 4001))]
    test_target_lst = [torch.LongTensor(test_labels[:700]),
                       torch.LongTensor(test_labels[700:1400]),
                       torch.LongTensor(test_labels[1400:])]

    return test_data_lst, test_target_lst


test_data_lst, test_target_lst = test_date('single channel data/testing_data.csv')

downsampling = Downsampling()
model = Upsampling(downsampling)
model.load_state_dict(torch.load('withoutA1.pkl'))
# model.eval()
loss_func = nn.CrossEntropyLoss()


test_accuracy = 0
test_loss = 0
test_recall = 0
test_f1 = 0
test_precision = 0
# list1 = []

from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np
with torch.no_grad():
    for k in range(3):
        # step = a
        test_out = model(test_data_lst[k])
        test_loss += loss_func(test_out, test_target_lst[k])
        prediction = torch.max(torch.softmax(test_out, 1), 1)[1]
        a, b, c, d = evaluation(test_target_lst[k], prediction)
        test_accuracy += a  # ((prediction == test_target_lst[k]).sum().item() / float(len(test_target_lst[k])))
        y_true = test_target_lst[k]
        y_pred = prediction
        test_precision += precision_score(y_true, y_pred, average='binary')
        test_recall += recall_score(y_true, y_pred, average='binary')
        test_f1 += f1_score(y_true, y_pred, average='binary')

test_accuracy /= 3
test_loss /= 3
test_recall /= 3
test_f1 /= 3
test_precision /= 3
print('single-channel model : test loss:', test_loss, "||", "test accuracy:", test_accuracy, 'test_recall', test_recall,
      'test_f1', test_f1,'test_precision',test_precision)
# test accuracy: 0.9647619047619047 test_recall 0.9722738749578422 test_f1 0.9681908743141023 test_precision 0.9642312309872633