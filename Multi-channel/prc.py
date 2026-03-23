import numpy as np
import torch


def Precision(y_true, y_pred):
    TP = np.sum(np.logical_and(np.equal(y_true, 1), np.equal(y_pred, 1)), 1)
    FP = np.sum(np.logical_and(np.equal(y_true, 0), np.equal(y_pred, 1)), 1)
    pre = TP / (TP + FP)
    return pre


def Recall(y_true, y_pred):
    TP = np.sum(np.logical_and(np.equal(y_true, 1), np.equal(y_pred, 1)), 1)
    FN = np.sum(np.logical_and(np.equal(y_true, 0), np.equal(y_pred, 0)), 1)
    rec = TP / (TP + FN)
    return rec


def accuracy(y_pred, y_ture):
    number = torch.eq(y_pred, y_ture).float().sum().item()
    total = len(y_pred)
    accuracy = number / total
    return accuracy


def F1_score(y_pred, y_true):
    TP = np.sum(np.logical_and(np.equal(y_true, 1), np.equal(y_pred, 1)), 1)
    FP = np.sum(np.logical_and(np.equal(y_true, 0), np.equal(y_pred, 1)), 1)
    FN = np.sum(np.logical_and(np.equal(y_true, 0), np.equal(y_pred, 0)), 1)
    f1 = (2 * TP) / (2 * TP + FP + FN)
    return f1



import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import cohen_kappa_score


def evaluation(y_test, y_predict):
    accuracy = classification_report(y_test, y_predict, output_dict=True)['accuracy']
    s = classification_report(y_test, y_predict, output_dict=True)['weighted avg']
    precision = s['precision']
    recall = s['recall']
    f1_score = s['f1-score']
    # kappa=cohen_kappa_score(y_test, y_predict)
    return accuracy, precision, recall, f1_score
