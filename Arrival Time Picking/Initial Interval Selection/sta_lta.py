import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from writer_in_excel import write_in_excel


sta_window = 1200 
lta_window = 4001 
threshold = 0.00 
threshold2 = 0.00 



plt.rcParams['font.family'] = 'Microsoft YaHei'
df = pd.read_csv('D:\Arrival Detection/Regression_data.csv', index_col=0).values
data_values = df[:, :-1]
data_values = torch.tensor(data_values).float()
signal = data_values[0].numpy()
label = pd.read_csv('D:\Arrival Detection/heatmaps.csv', index_col=0).values
label_values = torch.tensor(label).float()


def sta_lta(signal, num, threshold):
    
    sta = torch.sum(np.abs(signal[num:num + 1000]))
    lta = torch.sum(np.abs(signal))
    ratio = sta / lta
    # return ratio
    if ratio > threshold:
        return num
    else:
        return False

def chubukuangxuan(sta_window ,lta_window,threshold,threshold2):
    index_list = []
    for num in range(100,110):
        for i in range(0, 3000, 100):
            a = sta_lta(data_values[num], i, threshold)
            index1 = torch.argmax(label_values[num], dim=-1)
            if a:
                if abs(int(index1) - a) <= 1000 and (int(index1) - a)>0:
                    print(int(index1) - a)
                    index_list.append(a)
                    break
                else:
                    for z in range(0, 3000, 100):
                        b = sta_lta(data_values[num], z, threshold2)
                        index1 = torch.argmax(label_values[num], dim=-1)
                        if b:
                            if abs(int(index1) - b) <= 1000 and (int(index1) - b)>0:
                                print('False1', int(index1) - b,'num',num)
                                index_list.append(b)
                                break
                            else:
                                print('False1仍超过1000', num)
                                break
                    break
            elif i == 2900:
                for z in range(0, 3000, 100):
                    b = sta_lta(data_values[num], z, 0.25)
                    index1 = torch.argmax(label_values[num], dim=-1)
                    if b:
                        if abs(int(index1) - b) <= 1000 and (int(index1) - b)>0:
                            print('False2', int(index1) - b,'num',num)
                            index_list.append(b)
                            break
                        else:
                            print('False2仍超过1000', num)
                            break

    return  index_list
new_data = []
new_map = []


def write(i,data1):
    x = range(1, 1201) 
    data = data_values[i, data1:data1 + 1200]
    label = label_values[i, data1:data1 + 1200]
    data = data.tolist()
    label = label.tolist()
    plt.subplot(2, 1, 1)
    plt.plot(x, data)
    plt.subplot(2, 1, 2)
    plt.plot(x, label)
    # plt.show()
    new_data.append(data)
    new_map.append(label)
index_list = chubukuangxuan(sta_window,lta_window,threshold,threshold2)
for i,d in enumerate(index_list):
    write(i,d)
write_in_excel(new_data, '数据/data.csv')
write_in_excel(new_map,'label.csv')