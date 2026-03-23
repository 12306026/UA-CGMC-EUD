import pandas as pd
import torch.utils.data as Data
from data import dataloader, test_date
from write_in_excel import write_in_excel
import torch
from accuracy import accuracy
import torch.nn as nn

from Net2 import DSWG


LR = 0.001
EPOCH = 40
dataloader_train = dataloader(r"C:\Users\Administrator\Desktop/data1.csv", r"C:\Users\Administrator\Desktop/label1.csv")
dataloader_test = test_date(r"C:\Users\Administrator\Desktop/data1.csv", r"C:\Users\Administrator\Desktop/label1.csv")

model = DSWG()
loss_func = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10,20,30], gamma=0.1)
dfhistory = pd.DataFrame(columns=['epoch', 'loss', 'acc', 'val_loss', 'val_acc'])


def train():
    best_test_acc = 0
    for epoch in range(EPOCH):
        loss_all = 0
        acc_all = 0
        a = 0
        for i, (bx, by) in enumerate(dataloader_train):
            a += 1
            out = model(bx)
            optimizer.zero_grad()
            loss = loss_func(out, by)
            loss_all += loss
            loss.backward()
            optimizer.step()
            acc_all += accuracy(out, by)
            # print(acc_all)
            # break
        loss_all = loss_all / a
        acc_all = acc_all / a
        print('epoch_train:', epoch + 1, 'loss:', loss_all.data.item(), 'accuracy', acc_all)
        # scheduler.step()
        with torch.no_grad():
            test_loss = 0
            test_acc = 0
            b = 0
            for i, (bx, by) in enumerate(dataloader_test):
                b += 1
                out = model(bx)
                test_loss += loss_func(out, by)
                test_acc += accuracy(out, by)
            test_acc /= b
            test_loss /= b
            print("epoch_test:", epoch + 1, "test loss:", test_loss.data.item(), "test accuracy:", test_acc)
            info = (epoch + 1, loss_all.data.item(), acc_all, test_loss.data.item(), test_acc)
            dfhistory.loc[epoch] = info
            if test_acc > best_test_acc:
                best_test_acc = test_acc
                torch.save(model.state_dict(), 'best_fan.pkl')
                print("best_test_acc", best_test_acc)
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), '2000_fan%d.pkl'%(epoch+1))
            write_in_excel(dfhistory, 'train_3_12_fan.csv')
    return dfhistory


a = train()