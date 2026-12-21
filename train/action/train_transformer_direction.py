from project_paths import MODEL_DIR
import os
import random
from datetime import datetime

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn

from transformer.transformer import TransformerClassifier
from train.action.predict import MODEL_SPECS, load_classifier
from datareader.datareader_action import read_data
from datareader.datareader_direction_raisehand import read_data
from utils.constant import Constant
from utils import show

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
base_path = os.path.dirname(os.path.abspath(__file__))

torch.manual_seed(3407)
np.random.seed(3407)
random.seed(3407)

slide_window_length = 20  # 序列长度
learning_rate: float = 0.00005
batch_size = 64
epochs = 200
model_path = str(MODEL_DIR / 'Transformer_DIRECTION.pth')

label_map = Constant.sub_label_split.direction_map_reverse
label_map_str = Constant.sub_label_split.direction_map
label_map_jp = Constant.sub_label_split.direction_map_jp

in_channel = 6
out_channel = len(label_map)
model = TransformerClassifier(input_dim=6, output_dim=out_channel, d_model=512, transformer_layers=3, nhead=8,
                              dropout=0.1).to(device)
model_load = TransformerClassifier(input_dim=6, output_dim=out_channel, d_model=512, transformer_layers=3, nhead=8,
                                   dropout=0.1).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
loss_function = nn.CrossEntropyLoss()


def train_model():
    # nothing
    data0, label0, _ = read_data(slide_window_length, data_type='np', with_rpy=True)
    label0[:] = 6
    # data
    data1, label1 = read_data(slide_window_length, filtered_label=[6, 7, 8, 9, 10, 11],
                              data_type='np',
                              with_rpy=False)
    # nothing
    data2, label2 = read_data(slide_window_length, filtered_label=[0, 1, 2, 3, 4, 5],
                              data_type='np',
                              with_rpy=False)
    label2[:] = 6

    data = np.concatenate((data0, data1, data2), axis=0)

    # Label processing (rounding to avoid float errors)
    label = np.concatenate((label0, label1, label2), axis=0)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(data[:, :, :in_channel], label, test_size=0.5, random_state=0)

    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_train = torch.tensor(y_train, dtype=torch.long).to(device)
    y_test = torch.tensor(y_test, dtype=torch.long).to(device)

    lost_arr = []
    for epoch in range(epochs):
        # train
        model.train()

        permutation = torch.randperm(X_train.size()[0])
        correct_train = 0
        num_sum_train = 0

        loss_per_epoch = 0.0
        for i in range(0, X_train.size()[0], batch_size):
            optimizer.zero_grad()
            indices = permutation[i:i + batch_size]
            input_data, label = X_train[indices], y_train[indices]
            if input_data.size(0) != batch_size:
                continue

            # forward (batch, 3 features(xyz) , 200 size_dim(时间维度) , 1 (空间维度), 1(空间维度))
            outputs = model(input_data)
            loss = loss_function(outputs, label)
            loss_per_epoch = loss_per_epoch + loss.item() / batch_size

            # 训练过程中 预测分类结果
            pred = outputs.argmax(dim=1, keepdim=True)  # 获取概率最大的索引
            correct_train += pred.eq(label.view_as(pred)).sum().item()
            num_sum_train += batch_size

            # BP
            loss.backward()
            optimizer.step()

        lost_arr.append(loss_per_epoch)

        print('epoch: {}, loss: {}'.format(epoch, loss_per_epoch))
        print(f'Accuracy: {correct_train}/{num_sum_train} ({100. * correct_train / num_sum_train:.0f}%)\n')

        test_model(model, X_test, y_test)

    # 展示训练Loss
    show.show_me_data0(lost_arr)

    # save my model
    torch.save(model.state_dict(), model_path)

    # Load Model
    model_load.load_state_dict(torch.load(model_path, map_location=device))

    # 测试模型
    confusion_matrix = test_model(model_load, X_test, y_test)

    show.show_me_hotmap(confusion_matrix.astype(int), label_map=label_map_str)


def test_model(model, test_data, test_label):
    model.eval()
    num_sum = 0
    correct = 0
    test_loss = 0
    confusion_matrix = np.zeros((len(label_map), len(label_map)))

    with torch.no_grad():
        for i in range(0, test_data.size()[0], batch_size):
            input_data, label = test_data[i: i + batch_size], test_label[i: i + batch_size]
            if label.size(0) != batch_size:
                continue

            outputs = model(input_data)
            pred = outputs.argmax(dim=1, keepdim=True)  # 获取概率最大的索引

            for (expected, actual) in zip(pred, label.reshape(batch_size, 1)):
                confusion_matrix[actual, expected] += 1
                if actual == expected:
                    correct += 1

            num_sum += batch_size

    print(
        f'\nTest set: Average loss: {test_loss / num_sum:.4f}, Accuracy: {correct}/{num_sum} ({100. * correct / num_sum:.0f}%)\n')

    return confusion_matrix


def apply_model(test_data, model_apply=None):
    if model_apply is None:
        model_apply = load_classifier(MODEL_SPECS['direction'], device)

    start_time = datetime.now()
    tensor_data = torch.tensor(test_data, dtype=torch.float32).to(device)
    data = tensor_data.unsqueeze(0)[:, :, :in_channel]
    outputs = model_apply(data)
    pred = outputs.argmax(dim=1, keepdim=True)
    # print(f"Model predict finished, start: {start_time} , end: {datetime.now()}")
    return label_map_jp.get(pred.item())


if __name__ == '__main__':
    train_model()
