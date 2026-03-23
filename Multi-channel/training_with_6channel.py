from ConvGRU import ConvGRU
import torch
import random
import torch.utils.data as Data
import pandas as pd
import numpy as np
import torch.nn as nn
from write_in_excel import write_in_excel

BATCH_SIZE = 32
LR = 1e-4
EPOCH = 20
PRE_TRAINED = False

dfhistory = pd.DataFrame(columns=['epoch', 'train_loss', 'val_loss', 'val_acc'])

data = pd.read_csv('D:\Signal Identification\six channel data/data.csv', index_col=0).values.reshape(-1, 6, 4001)
label = pd.read_csv('D:\Signal Identification\six channel data/label.csv', index_col=0).values.reshape(-1)

data2 = pd.read_csv('D:\data/data.csv', index_col=0)
data2 = data2.values[:,4:].reshape(-1,6,4001)
label2 = pd.read_csv('D:\data/label.csv', index_col=0).values.reshape(-1)
# data = pd.read_csv('D:\data/data.csv', index_col=0).values.reshape(-1, 6, 4001)
# label = pd.read_csv('D:\data/label.csv', index_col=0).values.reshape(-1)


train_data_tensor1 = torch.Tensor(data[:1050])
train_label_tensor1 = torch.LongTensor(label[:1050])

test_data_tensor1 = torch.Tensor(data[1050:])
test_label_tensor1 = torch.LongTensor(label[1050:])

train_data_tensor2 = torch.Tensor(data2[:480])
train_label_tensor2 = torch.LongTensor(label2[:480])

test_data_tensor2 = torch.Tensor(data2[480:])
test_label_tensor2 = torch.LongTensor(label2[480:])

dataloader1 = Data.DataLoader(Data.TensorDataset(train_data_tensor1, train_label_tensor1), batch_size=BATCH_SIZE,
                             shuffle=True)
dataloader2 = Data.DataLoader(Data.TensorDataset(train_data_tensor2, train_label_tensor2), batch_size=BATCH_SIZE,
                             shuffle=True)
model = ConvGRU()
if PRE_TRAINED == True:
    model.load_state_dict(torch.load(''))

loss_func = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
# optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
# optimizer = torch.optim.RMSProp(model.parameters(), lr=LR)
# optimizer = torch.optim.SGD(model.parameters(), lr=LR)
best_test_acc = 0
for epoch in range(EPOCH):

    for i, (bx, by) in enumerate(dataloader1):
        out = model(bx)
        optimizer.zero_grad()
        loss = loss_func(out, by)
        loss.backward()
        optimizer.step()
    for i, (bx, by) in enumerate(dataloader2):
        out = model(bx)
        optimizer.zero_grad()
        loss = loss_func(out, by)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        test_out1 = model(test_data_tensor1)
        test_loss1 = loss_func(test_out1, test_label_tensor1)
        prediction1 = torch.max(torch.softmax(test_out1, 1), 1)[1]
        test_accuracy1 = (prediction1 == test_label_tensor1).sum().item() / float(len(test_label_tensor1))
        test_out2 = model(test_data_tensor2)
        test_loss2 = loss_func(test_out2, test_label_tensor2)
        prediction2 = torch.max(torch.softmax(test_out2, 1), 1)[1]
        test_accuracy2 = (prediction2 == test_label_tensor2).sum().item() / float(len(test_label_tensor2))
        test_loss = (test_loss2+test_loss1)/2
        test_accuracy = (test_accuracy1+test_accuracy2)/2
        print("epoch : ", epoch, " | train loss : ", loss.data.item(), " | test loss : ", test_loss.data.item(),
              " | test accuracy : ", test_accuracy)
        info = (epoch, loss.data.item(), test_loss.data.item(), test_accuracy)
        dfhistory.loc[epoch] = info
        if test_accuracy > best_test_acc:
            best_test_acc = test_accuracy
            torch.save(model.state_dict(), 'six.pkl')
            print("best_test_acc", best_test_acc)
        write_in_excel(dfhistory, 'train_6channel_1.csv')
