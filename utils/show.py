import matplotlib.pyplot as plt
import numpy as np
import japanize_matplotlib  # 使用内置 IPAexGothic，支持日文及全角括号。

from utils.constant import Constant


def show_me_data0(np_arr):
    fig, ax = plt.subplots()
    ax.plot(np_arr)
    plt.show()
    return plt



def show_me_accuracy(accuracies):
    train_accuracies, test_accuracies = zip(*accuracies)
    # 绘制曲线
    epochs = range(1, len(accuracies) + 1)  # epoch 数
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_accuracies, label="Train Accuracy", color='blue', marker='o')
    plt.plot(epochs, test_accuracies, label="Test Accuracy", color='red', marker='x')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Train and Test Accuracy over Epochs')
    plt.legend()
    plt.grid(True)
    plt.show()



def show_me_hotmap(mat, cm_title='Confusion Matrix', show=True, label_map=Constant.label_map.action_map_en):
    plt.imshow(mat, cmap='Blues', interpolation='nearest')
    plt.colorbar()
    plt.title(cm_title)
    # 在每个单元格的中心显示数字
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            plt.text(j, i, f'{mat[i, j]}', ha='center', va='center', color='black')

    # 添加颜色条
    plt.xticks(np.arange(mat.shape[0]), labels=list(label_map.keys()))
    plt.xticks(rotation=90)
    plt.yticks(np.arange(mat.shape[1]), labels=list(label_map.keys()))
    if show:
        plt.show()
    return plt



def real_time_show_phone_data(float_matrix, model_pred):
    """更新手机加速度曲线，并显示学生 Transformer 的动作和方向预测。"""
    plt.ion()
    x_data = np.arange(float_matrix.shape[0])
    if not hasattr(real_time_show_phone_data, 'initialized'):
        fig, ax = plt.subplots()
        real_time_show_phone_data.fig = fig
        real_time_show_phone_data.ax = ax
        real_time_show_phone_data.lines = [
            ax.plot(x_data, float_matrix[:, i], label=f'acc_{axis}', color=color)[0]
            for i, (axis, color) in enumerate(zip('xyz', ('red', 'green', 'blue')))
        ]
        ax.legend()
        real_time_show_phone_data.initialized = True
    else:
        for i, line in enumerate(real_time_show_phone_data.lines):
            line.set_data(x_data, float_matrix[:, i])

    ax = real_time_show_phone_data.ax
    ax.set_xlim(0, max(1, len(float_matrix) * 1.1))
    low, high = np.min(float_matrix[:, :3]), np.max(float_matrix[:, :3])
    margin = max((high - low) * 0.1, 0.01)
    ax.set_ylim(low - margin, high + margin)
    if isinstance(model_pred, dict):
        title = (f"動作: {model_pred['action']}\n"
                 f"方向: {model_pred['direction']}")
    else:
        title = f'モデル予測: {model_pred}'
    ax.set_title(title, fontsize=16, fontweight='bold')
    real_time_show_phone_data.fig.tight_layout()
    plt.draw()
    plt.pause(0.01)
