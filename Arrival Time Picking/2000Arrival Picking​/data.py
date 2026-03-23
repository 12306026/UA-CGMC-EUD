import pandas as pd
import torch
import torch.utils.data as Data


def dataloader(path1, path2):
    BATCH_SIZE = 32
    data = pd.read_csv(path1, header=None).values
    data_values = data[204:, ]
    label = pd.read_csv(path2, header=None).values
    label = label[204:, ]
    # label_d = torch.tensor(label).float()
    # a = range(1,1201)
    # plt.plot(a, label_d[3].view(1200).tolist())
    data_values = torch.tensor(data_values)
    label = torch.tensor(label)
    data_values = data_values.float()
    label_values = label.float()
    train_data = data_values.requires_grad_(True).reshape((-1, 1, 2000))
    label_data = label_values.reshape((-1, 1,2000))
    dataloader = Data.DataLoader(Data.TensorDataset(train_data, label_data), batch_size=BATCH_SIZE, shuffle=True)
    return dataloader


def test_date(path1, path2):
    BATCH_SIZE = 32
    data = pd.read_csv(path1,header=None).values
    data_values = data[:204, ]
    label = pd.read_csv(path2, header=None).values
    label = label[:204, ]
    data_values = torch.tensor(data_values)
    label = torch.tensor(label)
    data_values = data_values.float()
    label_values = label.float()
    train_data = data_values.reshape((-1, 1, 2000))
    label_data = label_values.reshape((-1, 1,2000))
    dataloader = Data.DataLoader(Data.TensorDataset(train_data, label_data), batch_size=BATCH_SIZE, shuffle=False)
    return dataloader

# import matplotlib.pyplot as plt
# df = pd.read_csv(r"C:\Users\Administrator\Desktop/data1.csv", header=None).values
# plt.rcParams['font.family'] = 'Microsoft YaHei'
# data_values = torch.tensor(df)
# data_values = data_values.float()
# data_ = []
# # 24 59 60 65  117
# for key in range(0,150):
#     if key == 24 or key == 59 or key == 60 or key == 65 or key == 117:
#         data_list = data_values[key].tolist()
#         data_.append(data_list)
#         print(len(data_))
# fig = plt.figure(figsize=(9,12))
# for i in range(5):
#     x = range(1,2001)
#     plt.subplot(5, 1, i+1)
#     plt.plot(x,data_[i],color = 'b',label='signal')
#     plt.legend(loc= 'upper left')
#     plt.xlabel('时间/ms')
#     plt.ylabel('振幅/V')
# plt.savefig('D:\paper/4/kuangxuan2')



# import matplotlib.pyplot as plt
# dataload = dataloader(r"C:\Users\Administrator\Desktop/data1.csv",r"C:\Users\Administrator\Desktop/label1.csv")
# for x,y in dataload:
#     a = range(1,2001)
#     plt.plot(a,x[5].view(2000).tolist())
#     plt.plot(a,y[5].view(2000).tolist())
#     plt.show()
#     print(y.shape)
#     break


# 0  10 13  18 23    24 59 60 65  117


import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Microsoft YaHei'
data = pd.read_csv('D:\Arrival Detection/Regression_data.csv', index_col=0).values
df = pd.read_csv(r"C:\Users\Administrator\Desktop/data1.csv", header=None).values
data_values = torch.tensor(data[:, :-1])
data_values = data_values.float()
data_values2 = torch.tensor(df)
data_values2 = data_values2.float()




for i in range(5):
    if i == 3:
        fig = plt.figure(figsize=(12, 3))
        x = range(1,2001)
        plt.subplot(1, 2, 2)
        plt.plot(x,data_values2[i].view(2000).tolist(),color = 'b',label='signal')
        plt.legend(loc= 'upper left')
        plt.xlabel('时间/ms')
        plt.ylabel('振幅/V')
        plt.gcf().subplots_adjust(left=0.20)
        x2 = range(1,4002)
        plt.subplot(1, 2, 1)
        plt.plot(x2, data_values[i].view(4001).tolist(), color='b', label='signal')
        plt.legend(loc='upper left')
        plt.gcf().subplots_adjust(bottom=0.20)
        plt.xlabel('时间/ms')
        plt.ylabel('振幅/V')
        # plt.show()
        plt.savefig('D:\paper1/4\kuangxuan/2000%d'%i,dpi = 300)