"""
评估指标工具
"""
import numpy as np


def calc_MAE(y_true, y_pred):
    """平均绝对误差"""
    return np.mean(np.abs(y_true - y_pred))


def calc_RMSE(y_true, y_pred):
    """均方根误差"""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def calc_MAPE(y_true, y_pred):
    """平均绝对百分比误差 (%)"""
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def calc_R2(y_true, y_pred):
    """决定系数 R^2"""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot


def evaluate_all(y_true, y_pred):
    """计算所有指标，返回字典"""
    return {
        "MAE": calc_MAE(y_true, y_pred),
        "RMSE": calc_RMSE(y_true, y_pred),
        "MAPE": calc_MAPE(y_true, y_pred),
        "R2": calc_R2(y_true, y_pred),
    }
