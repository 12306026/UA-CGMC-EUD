import pandas as pd
import torch
import torch.utils.data as Data


def dataloader(path):
    BATCH_SIZE = 64
    data = pd.read_csv(path, index_col=0).values
    data_values = data[:, :-1]
    label_values = data[:, -1]
    train_data = torch.Tensor(data_values).requires_grad_(True).reshape((-1, 1, 4001))
    test_data = torch.LongTensor(label_values)
    dataloader = Data.DataLoader(Data.TensorDataset(train_data,test_data), batch_size=BATCH_SIZE, shuffle=True)
    return dataloader

def test_date(path):
    data = data = pd.read_csv(path, index_col=0).values
    data_values = data[:, :-2]
    label_values = data[:, -1]
    train_data_lst = [torch.Tensor(data_values[:700]).reshape((-1, 1, 4001)),
                      torch.Tensor(data_values[700:1400]).reshape((-1, 1, 4001)),
                      torch.Tensor(data_values[1400:]).reshape((-1, 1, 4001))]
    train_target_lst = [torch.LongTensor(label_values[:700]),
                        torch.LongTensor(label_values[700:1400]),
                        torch.LongTensor(label_values[1400:])]
    return train_data_lst,train_target_lst
