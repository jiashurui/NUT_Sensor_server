from project_paths import DUMMY_DATA_DIR

import numpy as np
import pandas as pd
import torch

from datareader.datareader_common import split_df_by_label_change, print_label_stats
from utils import constant
from utils.global_tramsform import transform_sensor_data_to_df, transform_sensor_data_to_df1
from utils.slidewindow import slide_window2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
label_map = constant.Constant.label_map.action_map_en_reverse


def read_data(slide_window_length, data_type='tensor', filtered_label=[], mapping_label={},
                                data_set='all',
                                with_rpy=False, need_transform=False):
    # 公开样例仅使用合成数据，不包含真实受试者记录。
    df = pd.read_csv(DUMMY_DATA_DIR / 'action.csv')

    # 按照int读取数据
    df['label'] = df['label'].astype(int)
    # 过滤掉-1, -1是实验时间外数据
    df = df[df['label'] != -1]

    # 对标签进行filter
    if filtered_label:
        df = df[~df['label'].isin(filtered_label)]
        df['label'] = df['label'].map(mapping_label)

    # 提取数据, 读取数据和标签(去除掉时间)
    df = df.iloc[:, 1:]

    # 如果设定划分数据集,按照行为个体进行提取
    if data_set == 'all':
        target_subject = [1, 2, 3, 4, 5]
    elif data_set == 'train':
        target_subject = [1, 2, 3]
    elif data_set == 'test':
        target_subject = [4, 5]

    df = df[df['subject'].isin(target_subject)]

    # 按照标签分割不同行为,确保不同行为数据不混在一起
    action_segment = split_df_by_label_change(df)

    result_list = []
    for i, seg in enumerate(action_segment):
        # 滑动窗口
        sub_df_list = slide_window2(seg, slide_window_length, 1.0)

        # 对每一个时间窗口进行的处理
        sub_process_list = []
        for every_window in sub_df_list:
            if need_transform:
                if with_rpy:
                    processed_list = transform_sensor_data_to_df1(every_window)
                else:
                    processed_list = transform_sensor_data_to_df(every_window)
            else:
                processed_list = every_window
            sub_process_list.append(processed_list)

        result_list.extend(sub_process_list)

    # 单独提取标签
    np_final_result = np.array(result_list)
    np_data = np_final_result[:, :, :9]
    np_subject_info = np_final_result[:, 0, -1]
    np_label = np_final_result[:, 0, -2]

    # 打印标签信息
    print_label_stats(np_label, label_map)

    if data_type == 'df':
        return result_list
    elif data_type == 'np':
        return np_data, np_label, np_subject_info

    return (torch.tensor(np_data, dtype=torch.float32).to(device),
            torch.tensor(np_label, dtype=torch.long).to(device),
            torch.tensor(np_subject_info, dtype=torch.float32).to(device))


if __name__ == '__main__':
    data, label, subject = read_data(20, data_set='all')
    print(data.shape)
