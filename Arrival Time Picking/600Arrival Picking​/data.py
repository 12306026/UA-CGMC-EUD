import pandas as pd
import torch
import torch.utils.data as Data


def dataloader(path1, path2):
    BATCH_SIZE = 32
    data = pd.read_csv(path1, header=None).values
    data_values = data[0:1300, ]
    label = pd.read_csv(path2, header=None).values
    label = label[0:1300, ]
    # label_d = torch.tensor(label).float()
    # a = range(1,1201)
    # plt.plot(a, label_d[3].view(1200).tolist())
    data_values = torch.tensor(data_values)
    label = torch.tensor(label)
    data_values = data_values.float()
    label_values = label.float()
    train_data = data_values.requires_grad_(True).reshape((-1, 1, 600))
    label_data = label_values.reshape((-1, 1, 600))
    dataloader = Data.DataLoader(Data.TensorDataset(train_data, label_data), batch_size=BATCH_SIZE, shuffle=True)
    return dataloader


def test_date(path1, path2):
    BATCH_SIZE = 32
    data = pd.read_csv(path1, header=None).values
    data_values = data[1300:, ]
    label = pd.read_csv(path2, header=None).values
    label = label[1300:, ]
    data_values = torch.tensor(data_values)
    label = torch.tensor(label)
    data_values = data_values.float()
    label_values = label.float()
    # for i in range(204):
    #     if i == 90:
    #         a = range(1, 601)
    #         fig = plt.figure()
    #         plt.subplot(2, 1, 1)
    #         print(data_values[i].view(600).tolist())
    #         plt.plot(a, data_values[i].view(600).tolist())
    #         plt.subplot(2, 1, 2)
    #         print(label_values[i].view(600).tolist())
    #         plt.plot(a, label_values[i].view(600).tolist())
    #         plt.show()
    #         # plt.savefig('D:\picture_of_weizhen\choice/pic%d'%i)
    train_data = data_values.reshape((-1, 1, 600))
    label_data = label_values.reshape((-1, 1, 600))
    dataloader = Data.DataLoader(Data.TensorDataset(train_data, label_data), batch_size=BATCH_SIZE, shuffle=False)
    return dataloader


# df = pd.read_csv(r"C:\Users\Administrator\Desktop/data_new.csv", header=None).values
# df1 = pd.read_csv(r"C:\Users\Administrator\Desktop/label_new.csv", header=None).values
# print(df1.shape)


import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Microsoft YaHei'
dataload = test_date(r"C:\Users\Administrator\Desktop/data_new1.csv",r"C:\Users\Administrator\Desktop/label_new1.csv")
for x,y in dataload:
    a = range(1,601)
    plt.plot(a,x[5].view(600).tolist())
    plt.plot(a,y[5].view(600).tolist(),color = 'r')
    plt.show()
    break


import matplotlib.pyplot as plt
# plt.rcParams['font.family'] = 'Microsoft YaHei'
# i = 200  # 0.89 0.89 0.96 0.99 0.76 0.99 0.92 0.9 0.9 0.96 0.95 0.92
# num = 200
# data = pd.read_csv(r"C:\Users\Administrator\Desktop/data_new1.csv", header=None).values
# label = pd.read_csv(r"C:\Users\Administrator\Desktop/label_new1.csv", header=None).values
# data_values = data[i:i + num, ].reshape(num, 1, -1)
# data_values = torch.tensor(data_values).float()
# label_values = label[i:i + num, ].reshape(num, 1, -1)
# label_values = torch.tensor(label_values).float()
# index1 = torch.argmax(label_values, dim=-1)
# index1 = index1.tolist()
#
#
#
#
# for key in range(200):
#     if key ==31:
#         x = range(1, 601)
#         # n = max(label_values[key])/max(x1[key])
#         # n = n.values
#         # x1 = [(float(i)-min(x1[key].values))/float(max(x1[key].values)-min(x1[key].values)) for i in x1[key]]
#         # draw = test_out[key].tolist()
#         # for m in draw:
#         #     y = [(float(i)-min(m))/float(max(m)-min(m)) for i in m]
#         # plt.plot(x, test_out[key].view(1200).tolist())
#         # plt.plot(x, label_values[key].view(1200).tolist())
#         # plt.show()
#         fig = plt.figure(figsize=(8, 8))
#         plt.subplot(2, 1, 1)
#         plt.plot(x, label_values[key].view(600).tolist(),label = 'signal')
#         plt.axvline(index1[key][0], color='r')
#         plt.xlabel('时间/ms')
#         plt.ylabel('振幅/V')
#         plt.text(index1[key][0] + 30,0.95,'到时点',fontsize = 12)
#         plt.subplot(2, 1, 2)
#         plt.plot(x, data_values[key].view(600).tolist(),label ='标签')
#         plt.axvline(index1[key][0], color='r')
#         plt.text(index1[key][0]-70, 0.15, '到时点', fontsize=12)
#         plt.xlabel('时间/ms')
#         plt.ylabel('振幅/V')
#         plt.savefig('D:\picture_of_weizhen\paper/pic%d'%key,dpi = 300)
#         plt.show()

# plt.rcParams['font.family'] = 'Microsoft YaHei'
# data = pd.read_csv(r"C:\Users\Administrator\Desktop/data_new1.csv", header=None).values
# df = pd.read_csv(r"C:\Users\Administrator\Desktop/data1.csv", header=None).values
# data_values = torch.tensor(data)
# data_values = data_values.float()
# data_values2 = torch.tensor(df)
# data_values2 = data_values2.float()
# data_ = []
# data__ = []
# # 0  9   12  17  22   23  58  59  67 92 116
# # 0  10 13  18 23 24 59 60 65  117
# for key in range(0,150):
#     if key == 0 or key == 9 or key == 12 or key == 17 or key == 22 or key == 23 or key == 58 or key == 59 or key == 67 or key ==116:
#         a = range(1, 601)
#         data_list = data_values[key].tolist()
#         data_.append(data_list)
#         print(len(data_))
# for key in range(0,150):
#     if key == 0 or key == 10 or key == 13 or key == 18 or key ==23 or key == 24 or key == 59 or key == 60 or key == 68 or key ==117:
#         a = range(1, 601)
#         data_list = data_values2[key].tolist()
#         data__.append(data_list)
#         print(len(data_))
#
# for i in range(10):
#     fig = plt.figure(figsize=(12, 3))
#     x = range(1,601)
#     plt.subplot(1, 2, 2)
#     plt.plot(x,data_[i],color = 'b',label='signal')
#     plt.legend(loc= 'upper left')
#     plt.xlabel('时间/ms')
#     plt.ylabel('振幅/V')
#     plt.gcf().subplots_adjust(bottom=0.20)
#     x2 = range(1,2001)
#     plt.subplot(1, 2, 1)
#     plt.plot(x2, data__[i], color='b', label='signal')
#     plt.legend(loc='upper left')
#     plt.gcf().subplots_adjust(bottom=0.20)
#     plt.xlabel('时间/ms')
#     plt.ylabel('振幅/V')
#     plt.savefig('D:\paper1/4/kuangxuan_600%d'%i,dpi=300)
#     # plt.show()

# #     #
# 0  9   12  17  22   23  58  59  67 92 116
# 0  10 13  18 23    24 59 60 65  117

# 1473  1207 1210 1212  1374  1269 1070  1074 954 860 730  746  414 418 419 488  8 130 149  156  179  151 277
# 1474  1375 1270 1213 1211 1208 1075 1071  955 861 747 731  489  420 419 415 278 180 157 152 150 131 9
 # for key in range(204):
    #     if key == 38 or key == 48 or key == 49 or key == 58 or key == 61:
    #         n = float(torch.max(label_values[key],dim=-1).values)/float(torch.max(data_values[key],dim=-1).values)
    #         yuan = label_values[key].tolist()
    #         now = test_out[key].tolist()
    #         data_list = [i/n for i in yuan[0]]
    #         label_list = [i/n  for i in now[0]]
    #         data_.append(data_list)
    #         label_.append(label_list)
    #         print(len(data_))
    # fig = plt.figure(figsize=(24,12))
    # for i in range(5):
    #     a = [38,48,49,58,61]
    #     plt.subplot(5, 1, i+1)
    #     plt.plot(x, label_[i],color = 'r',label='test')
    #     plt.plot(x, data_values[a[i]].view(1800).tolist(),color = 'b',label = 'signal')
    #     plt.plot(x,data_[i],color = 'k',label='label')
    #     plt.legend(loc= 'upper right')
    #     plt.xlabel('时间/ms')
    #     plt.ylabel('振幅/V')
    # plt.savefig('D:\paper/4/1800/pic')