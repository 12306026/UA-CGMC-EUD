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


# data = pd.read_csv(r"C:\Users\Administrator\Desktop/data_kuangxuan_2000.csv", header=None).values
# label = pd.read_csv(r"C:\Users\Administrator\Desktop/label_kuangxuan_2000.csv", header=None).values
# label1 = pd.read_csv(r"C:\Users\Administrator\Desktop/label1.csv").values



# import matplotlib.pyplot as plt
# plt.rcParams['font.family'] = 'Microsoft YaHei'
# i = 200  # 0.89 0.89 0.96 0.99 0.76 0.99 0.92 0.9 0.9 0.96 0.95 0.92
# num = 200
# data = pd.read_csv(r"C:\Users\Administrator\Desktop/data_kuangxuan_2000.csv", header=None).values
# label = pd.read_csv(r"C:\Users\Administrator\Desktop/label_kuangxuan_2000.csv", header=None).values
# data_values = data[i:i + num, ].reshape(num, 1, -1)
# data_values = torch.tensor(data_values).float()
# label_values = label[i:i + num, ].reshape(num, 1, -1)
# label_values = torch.tensor(label_values).float()
# label_t = pd.read_csv(r"C:\Users\Administrator\Desktop/label1.csv", header=None).values
# label_values_t = torch.tensor(label_t).float()
# index1 = torch.argmax(label_values, dim=-1)
# index2 = index1 + 300
# index1 = index1.tolist()
# index2 = index2.tolist()
#
#
#
# for key in range(200):
#     if key ==31:
#         x = range(1, 2001)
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
#         plt.plot(x, label_values[key].view(2000).tolist(),label = 'signal')
#         plt.axvline(index1[key][0] + 300, color='r')
#         plt.xlabel('时间/ms')
#         plt.ylabel('振幅/V')
#         plt.text(index1[key][0] + 350,0.7,'到时点',fontsize = 12)
#         plt.subplot(2, 1, 2)
#         plt.plot(x, data_values[key].view(2000).tolist(),label ='标签')
#         plt.axvline(index1[key][0] + 300, color='r')
#         plt.text(index1[key][0] + 100, 0.15, '到时点', fontsize=12)
#         plt.xlabel('时间/ms')
#         plt.ylabel('振幅/V')
#         plt.savefig('D:\picture_of_weizhen\paper/pic%d'%key,dpi = 300)
#         plt.show()
