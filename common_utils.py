import numpy as np
import os
import json
import random
import torch

from preprocess.feateure_extractpr import extract_features
from preprocess.data_preprocessing import pad_zeros

# #从给定的数据读取器中读取指定大小的数据块（chunk）。它会累积读取的结果，直到达到 chunk_size 指定的数量，并返回整理后的数据字典。
# def read_chunk(reader, chunk_size):
#     data = {}
#     for i in range(chunk_size):
#         ret = reader.read_next()
#         for k, v in ret.items():
#             if k not in data:
#                 data[k] = []
#             data[k].append(v)
#     data["header"] = data["header"][0]
#     return data

def convert_to_dict(data, header, channel_info):
    """ convert data from readers output in to array of arrays format """
    ret = [[] for i in range(data.shape[1] - 1)]
    for i in range(1, data.shape[1]):
        ret[i-1] = [(t, x) for (t, x) in zip(data[:, 0], data[:, i]) if x != ""]
        channel = header[i]
        if len(channel_info[channel]['possible_values']) != 0:
            ret[i-1] = list(map(lambda x: (x[0], channel_info[channel]['values'][x[1]]), ret[i-1]))
        ret[i-1] = list(map(lambda x: (float(x[0]), float(x[1])), ret[i-1]))
    return ret


def extract_features_from_rawdata(chunk, header, period, features):
    with open(os.path.join(os.path.dirname(__file__), "resources/channel_info.json")) as channel_info_file:
        channel_info = json.loads(channel_info_file.read())
    data = [convert_to_dict(X, header, channel_info) for X in chunk]
    return extract_features(data, period, features)

def pad_zeros(arr, min_length=None):
    """
    `arr` can be a list of `np.array`s or a single `np.array`.

    The function appends zeros to every `np.array` in `arr`
    to equalize their first axis lengths and returns a tensor on the specified device.
    """
    # 确保输入是一个 NumPy 数组
    if not isinstance(arr, np.ndarray):
        raise TypeError("Input 'arr' must be a single NumPy array.")
    dtype = arr.dtype
    current_len = arr.shape[0]
    # 如果指定了最小长度且当前长度小于最小长度，则使用最小长度
    if min_length is not None:
        max_len = max(current_len, min_length)
    else:
        max_len = current_len
    # 计算需要填充的零的数量
    padding_size = max_len - current_len
    # 如果需要填充零
    if padding_size > 0:
        padding_shape = (padding_size,) + arr.shape[1:]
        padding = np.zeros(padding_shape, dtype=dtype)
        arr_padded = np.concatenate([arr, padding], axis=0)
    else:
        arr_padded = arr
    # 将 NumPy 数组转换为 PyTorch 张量并移动到指定设备
    # 使用 torch.from_numpy 将 NumPy 数组转换为 PyTorch 张量，并移动到指定设备
    tensor = torch.from_numpy(arr_padded)
    return tensor

def read_chunk(reader, pid_index, discretizer, normalizer, device):
    dataset = {}
    for pid in pid_index:
        indices = reader.get_indices_by_pid(pid)
        patient_data = []
        admit_count = 0
        for index in indices:
            admit_count +=1
            example = reader.read_example(index)
            #data_discretized = [discretizer.transform(X)[0] for X in example["X"]]
            data_discretized = [discretizer.transform(X, header=example.get('header'), pid=pid,
                                                      admit_time=admit_count)[0] for X in example["X"]]
            # 标准化
            if normalizer is not None:
                data_normalized = [normalizer.transform(X) for X in data_discretized]
            else:
                data_normalized = data_discretized

            # 填充零
            # 返回形状为 (N_bins, N_features) 的张量
            data_normalized_np = data_normalized[0]
            data_padded = pad_zeros(data_normalized_np, device=device)
            #data_tensor = torch.as_tensor(data_padded, device=device)
            patient_data.append(data_padded)
        dataset[pid] = patient_data

    return dataset
