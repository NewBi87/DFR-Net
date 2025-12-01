import torch
import numpy as np
import pickle
from sklearn.metrics import f1_score, roc_auc_score

# 评估函数
#计算 F1 分数，用于评估多标签分类任务的性能。
def f1(y_true_hot, y_pred, metrics='weighted'):
    result = np.zeros_like(y_true_hot)
    for i in range(len(result)):
        true_number = np.sum(y_true_hot[i] == 1)
        result[i][y_pred[i][:true_number]] = 1
    return f1_score(y_true=y_true_hot, y_pred=result, average=metrics, zero_division=0)

#: 计算 Top-K 精确率（Precision@K）和召回率（Recall@K），用于评估多标签分类任务的性能。
def top_k_prec_recall(y_true_hot, y_pred, ks):
    a = np.zeros((len(ks),))
    r = np.zeros((len(ks),))
    for pred, true_hot in zip(y_pred, y_true_hot):
        true = np.where(true_hot == 1)[0].tolist()
        t = set(true)
        for i, k in enumerate(ks):
            p = set(pred[:k])
            it = p.intersection(t)
            a[i] += len(it) / k
            # r[i] += len(it) / min(k, len(t))
            r[i] += len(it) / len(t)
    return a / len(y_true_hot), r / len(y_true_hot)

#计算预测结果中历史发生过的标签和未发生过的标签的正确率，用于评估模型对历史信息的利用情况。
def calculate_occurred(historical, y, preds, ks):
    # y_occurred = np.sum(np.logical_and(historical, y), axis=-1)
    # y_prec = np.mean(y_occurred / np.sum(y, axis=-1))
    r1 = np.zeros((len(ks), ))
    r2 = np.zeros((len(ks),))
    n = np.sum(y, axis=-1)
    for i, k in enumerate(ks):
        # n_k = np.minimum(n, k)
        n_k = n
        pred_k = np.zeros_like(y)
        for T in range(len(pred_k)):
            pred_k[T][preds[T][:k]] = 1
        # pred_occurred = np.sum(np.logical_and(historical, pred_k), axis=-1)
        pred_occurred = np.logical_and(historical, pred_k)
        pred_not_occurred = np.logical_and(np.logical_not(historical), pred_k)
        pred_occurred_true = np.logical_and(pred_occurred, y)
        pred_not_occurred_true = np.logical_and(pred_not_occurred, y)
        r1[i] = np.mean(np.sum(pred_occurred_true, axis=-1) / n_k)
        r2[i] = np.mean(np.sum(pred_not_occurred_true, axis=-1) / n_k)
    return r1, r2

#评估模型在诊断代码预测任务上的性能，包括损失、F1 分数、Top-K 召回率以及历史发生率。
def evaluate_codes(model, dataset, loss_fn, output_size, timeseries_data, historical=None, save_data=False):
    model.eval()                    #设置为评估模式
    total_loss = 0.0
    labels = dataset.label()        #获取真实标签，EHRDataset 的 label() 方法返回整个数据集的标签数组，类型为ndarray：，形状为：[patient_num, label_nums]
    preds = []   #用于收集每个批次的预测结果
    patient_id = []
    for step in range(len(dataset)):                                    #EHRDataset 实现了 __len__ 方法，返回数据集中的批次数。
        code_x, visit_lens, divided, y, neighbors, pids = dataset[step]       #获取该批次数据

        output = model(code_x, divided, neighbors, visit_lens, pids, timeseries_data)          #获取模型对当前批次的预测，使用模型对当前批次的数据进行预测。EHRDataset 提供的 code_x、divided、neighbors 和 visit_lens 是模型输入所需的各种特征。
        pred = torch.argsort(output, dim=-1, descending=True)           #对模型输出按类别维度进行排序，pred的形状是[batch_size, num_labels],tensor类型
        preds.append(pred)                                              #添加预测结果,长度等于数据集中批次数目，而每个元素都是一个形状为 [batch_size, num_labels] 的张量列表list。
        patient_id.append((pids))
        loss = loss_fn(output, y)                                       #计算损失
        total_loss += loss.item() * output_size * len(code_x)           #累积当前批次的损失值到total_loss中。这里乘以output_size和len(code_x)是为了考虑到批次大小和输出维度的影响。然而，这种累积方式可能会导致总损失值过大，通常只需要loss.item() * len(code_x)即可。
        print('\r    Evaluating step %d / %d' % (step + 1, len(dataset)), end='')
    avg_loss = total_loss / dataset.size()                              #计算平均损失
    preds = torch.vstack(preds).detach().cpu().numpy()
    f1_score = f1(labels, preds)                                        #调用前面定义的f1函数计算F1分数。
    prec, recall = top_k_prec_recall(labels, preds, ks=[10, 20, 30, 40])    #调用top_k_prec_recall函数计算Top-K精确率和召回率。
    if historical is not None:                                          #如果提供了历史标签信息，则继续执行以下代码块。
        r1, r2 = calculate_occurred(historical, labels, preds, ks=[10, 20, 30, 40]) #调用calculate_occurred函数计算历史发生过的标签和未发生过的标签的正确率。
        print('\r    Evaluation: loss: %.4f --- f1_score: %.4f --- top_k_recall: %.4f, %.4f, %.4f, %.4f  --- occurred: %.4f, %.4f, %.4f, %.4f  --- not occurred: %.4f, %.4f, %.4f, %.4f'
              % (avg_loss, f1_score, recall[0], recall[1], recall[2], recall[3], r1[0], r1[1], r1[2], r1[3], r2[0], r2[1], r2[2], r2[3]))
    else:
        print('\r    Evaluation: loss: %.4f --- f1_score: %.4f --- top_k_recall: %.4f, %.4f, %.4f, %.4f'
              % (avg_loss, f1_score, recall[0], recall[1], recall[2], recall[3]))

    if save_data:
        patient_id = np.concatenate(patient_id)
        actual_labels = [np.where(row == 1)[0].tolist() for row in labels]

        np.save('preds.npy', preds)
        np.save('patient_id.npy', patient_id)
        with open('actual_labels.pkl', 'wb') as f:
            pickle.dump(actual_labels, f)

    return avg_loss, f1_score       #返回平均损失和F1分数，作为函数的输出。

#评估模型在心力衰竭预测任务上的性能，包括损失、AUC 和 F1 分数。
def evaluate_hf(model, dataset, loss_fn, output_size=1, historical=None):
    model.eval()
    total_loss = 0.0
    labels = dataset.label()
    outputs = []
    preds = []
    for step in range(len(dataset)):
        code_x, visit_lens, divided, y, neighbors = dataset[step]
        output = model(code_x, divided, neighbors, visit_lens).squeeze()
        loss = loss_fn(output, y)
        total_loss += loss.item() * output_size * len(code_x)
        output = output.detach().cpu().numpy()
        outputs.append(output)
        pred = (output > 0.5).astype(int)
        preds.append(pred)
        print('\r    Evaluating step %d / %d' % (step + 1, len(dataset)), end='')
    avg_loss = total_loss / dataset.size()
    outputs = np.concatenate(outputs)
    preds = np.concatenate(preds)
    auc = roc_auc_score(labels, outputs)
    f1_score_ = f1_score(labels, preds)
    print('\r    Evaluation: loss: %.4f --- auc: %.4f --- f1_score: %.4f' % (avg_loss, auc, f1_score_))
    return avg_loss, f1_score_
