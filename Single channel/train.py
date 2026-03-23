from Net import *
import pandas as pd
import torch.utils.data as Data

LR = 1e-4
EPOCH = 20
PRE_TRAINED = False
from data import *

dataloader_train = dataloader('single channel data/training_data.csv')
train_data_lst, train_target_lst = test_date('single channel data/training_data.csv')
test_data_lst, test_target_lst = test_date('single channel data/testing_data.csv')
dfhistory = pd.DataFrame(columns=['epoch', 'val_loss', 'val_acc'])

downsampling = Downsampling()
model = Upsampling(downsampling)

if PRE_TRAINED == True:
    model.load_state_dict(torch.load(''))  # selectively load pre-trained parameters

loss_func = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)


# optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
# optimizer = torch.optim.RMSProp(model.parameters(), lr=LR)
# optimizer = torch.optim.SGD(model.parameters(), lr=LR)

def train():
    best_test_acc = 0
    for epoch in range(EPOCH):
        for i, (bx, by) in enumerate(dataloader_train):
            out = model(bx)
            optimizer.zero_grad()
            loss = loss_func(out, by)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            test_accuracy = 0
            test_loss = 0
            for k in range(3):
                test_out = model(test_data_lst[k])
                test_loss += loss_func(test_out, test_target_lst[k])
                prediction = torch.max(torch.softmax(test_out, 1), 1)[1]
                test_accuracy += ((prediction == test_target_lst[k]).sum().item() / float(len(test_target_lst[k])))
            test_accuracy /= 3
            test_loss /= 3
            print("epoch : ", epoch, " | test loss : ", test_loss.data.item(), " | test accuracy : ", test_accuracy)
            info = (epoch, test_loss.data.item(), test_accuracy)
            dfhistory.loc[epoch] = info
            if test_accuracy > best_test_acc:
                best_test_acc = test_accuracy
                torch.save(model.state_dict(), 'withoutA1.pkl')
                print("best_test_acc", best_test_acc)
    return dfhistory


data = train()
from write_in_excel import write_in_excel

write_in_excel(data, 'train_7_3.csv')
