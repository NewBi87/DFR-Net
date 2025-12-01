import os
import pickle
import torch
import numpy as np
import random
import re

from preprocess import load_sparse
#多个辅助函数和类，它们在数据加载、学习率调度以及时间格式化等方面提供了重要的支持。
# 加载邻接矩阵adj
def load_adj(path, device=torch.device('cpu')):
    filename = os.path.join(path, 'code_adj.npz')
    adj = torch.from_numpy(load_sparse(filename)).to(device=device, dtype=torch.float32)
    return adj

# 自定义数据类，负责加载和预处理 EHR 数据，并提供迭代器接口以供训练和评估使用。
'''
添加功能：索引：保持 train_pids 和 train_code_x 之间的索引关系
在 EHRDataset 类中添加一个 pids 属性，并在 _load 方法中加载 pids.pkl 文件中的 train_pids 列表。然后在 __getitem__ 中返回相应的 pid，以便在需要时可以追踪到原始的患者 ID。
'''
class EHRDataset:
    def __init__(self, data_path, label='m', batch_size=32, shuffle=True, device=torch.device('cpu')):
        super().__init__()
        self.path = data_path
        self.code_x, self.visit_lens, self.y, self.divided, self.neighbors, self.pids = self._load(label)

        self._size = self.code_x.shape[0]
        self.idx = np.arange(self._size)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.device = device

    # 从磁盘加载数据文件，包括诊断代码、就诊次数、标签、分割索引和邻居信息。
    def _load(self, label):
        # 判断当前数据集
        dataset_type = os.path.basename(os.path.normpath(self.path))
        if dataset_type not in['train','valid','test']:
            raise ValueError("Invalid dataset type. Expected 'train', 'valid', or 'test'.")
        # 获取父目录
        dataset_parent_path = os.path.dirname(os.path.dirname(self.path))

        # 构建 pids.pkl 的相对路径
        encoded_path = os.path.join(dataset_parent_path, 'encoded', 'pids.pkl')

        # 加载 pids.pkl 文件
        with open(encoded_path, 'rb') as f:
            pids_dict = pickle.load(f)

        # 根据 dataset_type 选择对应的 pids
        if dataset_type == 'train':
            pids = pids_dict['train_pids']
        elif dataset_type == 'valid':
            pids = pids_dict['valid_pids']
        elif dataset_type == 'test':
            pids = pids_dict['test_pids']

        code_x = load_sparse(os.path.join(self.path, 'code_x.npz'))
        visit_lens = np.load(os.path.join(self.path, 'visit_lens.npz'))['lens']
        if label == 'm':
            y = load_sparse(os.path.join(self.path, 'code_y.npz'))
        elif label == 'h':
            y = np.load(os.path.join(self.path, 'hf_y.npz'))['hf_y']
        else:
            raise KeyError('Unsupported label type')
        divided = load_sparse(os.path.join(self.path, 'divided.npz'))
        neighbors = load_sparse(os.path.join(self.path, 'neighbors.npz'))
        return code_x, visit_lens, y, divided, neighbors, pids

    # 在每个epoch结束时打乱数据索引
    # pids 和 code_x 之间的对应关系不会被破坏，因为它们都是根据同一个 self.idx 来选择的。
    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.idx)

    # 返回数据集大小
    def size(self):
        return self._size

    # 返回标签
    def label(self):
        return self.y

    # 返回数据集的批次数量
    def __len__(self):
        len_ = self._size // self.batch_size
        return len_ if self._size % self.batch_size == 0 else len_ + 1

    # 根据索引返回一个批次的数据，并将数据移动到指定设备。
    def __getitem__(self, index):
        device = self.device
        start = index * self.batch_size
        end = start + self.batch_size
        slices = self.idx[start:end]
        code_x = torch.from_numpy(self.code_x[slices]).to(device)
        visit_lens = torch.from_numpy(self.visit_lens[slices]).to(device=device, dtype=torch.long)
        y = torch.from_numpy(self.y[slices]).to(device=device, dtype=torch.float32)
        divided = torch.from_numpy(self.divided[slices]).to(device)
        neighbors = torch.from_numpy(self.neighbors[slices]).to(device)
        pids = self.pids[slices]  # 返回对应的 pids
        return code_x, visit_lens, divided, y, neighbors, pids

class Reader:
    def __init__(self, dataset_dir, listfile=None):
        self._dataset_dir = dataset_dir
        self._current_index = 0
        if listfile is None:
            listfile_path = os.path.join(dataset_dir, "listfile.csv")
        else:
            listfile_path = listfile
        with open(listfile_path, "r") as lfile:
            self._data = lfile.readlines()
        self._listfile_header = self._data[0]
        self._data = self._data[1:]

    def get_number_of_examples(self):
        return len(self._data)

    def random_shuffle(self, seed=None):
        if seed is not None:
            random.seed(seed)
        random.shuffle(self._data)

    def read_example(self, index):
        raise NotImplementedError()

    def read_next(self):
        to_read_index = self._current_index
        self._current_index += 1
        if self._current_index == self.get_number_of_examples():
            self._current_index = 0
        return self.read_example(to_read_index)
# 时间序列读取类
class TimeSeriesReader(Reader):
    def __init__(self, dataset_dir, listfile=None, device=torch.device('cpu')):
        super().__init__(dataset_dir, listfile)  # 使用 super() 调用父类构造函数
        self._data = [line.strip() for line in self._data]  # 修改 _data 的格式 #改line.split(',')为line.strip()
        self.device = device

    # 读取单个时间序列文件的内容
    # 接受文件名作为参数，返回的是时间序列数据和列名
    def _read_timeseries(self, ts_filename):
        ret = []
        data = {}
        with open(os.path.join(self._dataset_dir, ts_filename), "r") as tsfile:
            header = tsfile.readline().strip().split(',')
            assert header[0] == "Hours"
            ret = []
            for line in tsfile:
                mas = line.strip().split(',')
                ret.append(np.array(mas))
                #ret.append(np.array(mas, dtype=np.float32))  # 确保数据类型为 float32
        #return (np.stack(ret), header)
            data["X"] = [np.stack(ret)]
            data["header"] = header
            data["name"] = ts_filename
        return data

    # 根据索引从listfile.csv中读取一个完整的样本呢
    # 不仅返回时间序列数据，还包括了文件名等额外的元信息。
    def read_example(self, index):
        if index < 0 or index >= len(self._data):
            raise ValueError("Index must be from 0 (inclusive) to number of lines (exclusive).")

        name = self._data[index]
        #(X, header) = self._read_timeseries(name)
        data = self._read_timeseries(name)

        # return {"X": X,
        #         "header": header,
        #         "name": name}
        return data

    def get_indices_by_pid(self, pid):
        # 定义正则表达式模式，用于匹配文件名
        pattern = re.compile(rf"^{pid}_episode\d+_timeseries\.csv$")

        indices = []
        for i, filename in enumerate(self._data):
            if pattern.match(filename):
                indices.append(i)

        return indices

    def get_device(self):
        return self.device


# 多步学习率调度器，它可以根据预定义的里程碑（milestones）调整学习率。
class MultiStepLRScheduler:
    def __init__(self, optimizer, epochs, init_lr, milestones, lrs):
        self.optimizer = optimizer  #优化器对象。
        self.epochs = epochs    #总训练轮数。
        self.init_lr = init_lr  #初始学习率。
        self.lrs = self._generate_lr(milestones, lrs)   #学习率调整的时间点。
        self.current_epoch = 0  #对应于每个里程碑的学习率。

    # 根据里程碑生成学习率序列。
    def _generate_lr(self, milestones, lrs):
        milestones = [1] + milestones + [self.epochs + 1]
        lrs = [self.init_lr] + lrs
        lr_grouped = np.concatenate([np.ones((milestones[i + 1] - milestones[i], )) * lrs[i]
                                     for i in range(len(milestones) - 1)])
        return lr_grouped

    # 在每个 epoch 结束时更新优化器的学习率。
    def step(self):
        lr = self.lrs[self.current_epoch]
        for group in self.optimizer.param_groups:
            group['lr'] = lr
        self.current_epoch += 1

    #重置当前 epoch 计数器。
    def reset(self):
        self.current_epoch = 0

# 将秒数格式化为更易读的时间字符串，适用于显示训练时间或剩余时间。
def format_time(seconds):
    if seconds <= 60:
        time_str = '%.1fs' % seconds
    elif seconds <= 3600:
        time_str = '%dm%.1fs' % (seconds // 60, seconds % 60)
    else:
        time_str = '%dh%dm%.1fs' % (seconds // 3600, (seconds % 3600) // 60, seconds % 60)
    return time_str
