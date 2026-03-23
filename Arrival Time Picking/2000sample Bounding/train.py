import pandas as pd
import torch.utils.data as Data
from data import dataloader, test_date
from write_in_excel import write_in_excel
import torch
import torch.nn as nn
from Net2 import DSWG


LR = 0.001
EPOCH = 40
dataloader_train = dataloader(r"C:\Users\Administrator\Desktop/data_kuangxuan_2000.csv", r"C:\Users\Administrator\Desktop/label_kuangxuan_2000.csv")
dataloader_test = test_date(r"C:\Users\Administrator\Desktop/data_kuangxuan_2000.csv", r"C:\Users\Administrator\Desktop/label_kuangxuan_2000.csv")

model = DSWG()
loss_func = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10,20,30], gamma=0.1)
dfhistory = pd.DataFrame(columns=['epoch', 'loss', 'val_loss'])


def train():
    best_test_acc = 0
    for epoch in range(EPOCH):
        loss_all = 0
        a = 0
        for i, (bx, by) in enumerate(dataloader_train):
            a += 1
            out = model(bx)
            optimizer.zero_grad()
            loss = loss_func(out, by)
            loss_all += loss
            loss.backward()
            optimizer.step()
            # print(acc_all)
            # break
        loss_all = loss_all / a
        print('epoch_train:', epoch + 1, 'loss:', loss_all.data.item())
        # scheduler.step()
        with torch.no_grad():
            test_loss = 0
            b = 0
            for i, (bx, by) in enumerate(dataloader_test):
                b += 1
                out = model(bx)
                test_loss += loss_func(out, by)
            test_loss /= b
            print("epoch_test:", epoch + 1, "test loss:", test_loss.data.item())
            info = (epoch + 1, loss_all.data.item(), test_loss.data.item())
            dfhistory.loc[epoch] = info
            # if test_acc > best_test_acc:
            #     best_test_acc = test_acc
            #     torch.save(model.state_dict(), 'best_kuangxuan.pkl')
            #     print("best_test_acc", best_test_acc)
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), 'cuo.pkl')
            write_in_excel(dfhistory, 'cuo.csv')
    return dfhistory


a = train()
