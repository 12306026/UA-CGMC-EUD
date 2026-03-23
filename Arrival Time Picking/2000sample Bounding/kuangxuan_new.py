import numpy as np
from write_in_excel import write_in_excel
import pandas as pd
import matplotlib.pyplot as plt
import torch
from Net2 import DSWG

i_ = 0  # 0.89 0.89 0.96 0.99 0.76 0.99 0.92 0.9 0.9 0.96 0.95 0.92
num = 1504
plt.rcParams['font.family'] = 'Microsoft YaHei'
data = pd.read_csv(r"C:\Users\Administrator\Desktop/data_kuangxuan_2000.csv", header=None).values
label = pd.read_csv(r"C:\Users\Administrator\Desktop/label1.csv", header=None).values
data_new = torch.tensor(data).float()
label_new = torch.tensor(label).float()
data_values = data[i_:i_ + num, ].reshape(num, 1, -1)
data_values = torch.tensor(data_values).float()
label_values = label[i_:i_ + num, ].reshape(num, 1, -1)
label_values = torch.tensor(label_values).float()
label_t = pd.read_csv(r"C:\Users\Administrator\Desktop/label1.csv", header=None).values
label_values_t = torch.tensor(label_t).float()
index1 = torch.argmax(label_values, dim=-1)
index2 = index1 + 300
model = DSWG()
model.load_state_dict(torch.load('2000_kuangxuan10.pkl'))
with torch.no_grad():
    test_out = model(data_values)

index_test = torch.argmax(test_out, dim=2)
index_test = index_test - 300
data_list = []
label_list = []

for i in range(i_, i_ + num):
    key = i - i_
    # x = range(1, 601)
    # fig = plt.figure()
    if int(index_test[key]) + 600 > 2000:
        print(i)
    elif int(index_test[key]) < 0:
        print(i)
    else:
        la = label_new[i, int(index_test[key]):int(index_test[key]) + 600].view(600)
        da = data_new[i, int(index_test[key]):int(index_test[key]) + 600].view(600)
        da = da.tolist()
        la = la.tolist()
        # plt.subplot(2, 1, 1)
        # plt.plot(x,da)
        # plt.subplot(2, 1, 2)
        # plt.plot(x, la)
        # plt.savefig('D:\picture_of_weizhen\choice/pic%d' % i)
        data_list.append(da)
        label_list.append(la)
    # print(index)

print(1)
write_in_excel(data_list, 'data_new.csv')
print(2)
write_in_excel(label_list, 'label_new.csv')

# 8 130 149 151 274 414 415  418  488 641  747 731  861  955 1205 1211 1212 1213 1214 1390 1430
# 641
# 1214
# 1430
# 1476
