from project_paths import DUMMY_DATA_DIR

import numpy as np
import pandas as pd
import torch

from datareader.datareader_common import print_label_stats, split_df_by_label_change
from utils import constant
from utils.global_tramsform import transform_sensor_data_to_df1, transform_sensor_data_to_df
from utils.slidewindow import slide_window2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
label_map = constant.Constant.sub_label_all.action_map_en_reverse


# 简单地获取一些特征(对比上面的, 活动区分没有那么精确)
def read_data(slide_window_length, data_type='tensor', filtered_label=[], with_rpy=False,
              need_transform=False, change=''):
    # 公开样例仅使用合成数据，不包含真实受试者记录。
    df = pd.read_csv(DUMMY_DATA_DIR / 'direction_raise_hand.csv')

    # 按照int读取数据
    df['label'] = df['label'].astype(int)

    # 对标签进行filter
    if filtered_label:
        df = df[~df['label'].isin(filtered_label)]

    # 提取数据, 读取数据和标签(去除掉时间)
    df = df.iloc[:, 1:11]
    if change == 'Y':
        df['label'] = df['label'].replace({0: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2})
    elif change == 'Z':
        df['label'] = df['label'].replace({6: 1, 9: 1, 7: 2, 10: 2, 8: 3, 11: 3})

    # 按照标签分割不同行为,确保不同行为数据不混在一起
    action_segment = split_df_by_label_change(df)

    final_result = []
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

        final_result.extend(sub_process_list)

    # 单独提取标签
    np_final_result = np.array(final_result)
    np_data = np_final_result[:, :, :9]
    np_label = np_final_result[:, 0, -1]

    # 打印标签信息
    print_label_stats(np_label, label_map)

    if data_type == 'df':
        return final_result
    elif data_type == 'np':
        return np_data, np_label

    return torch.tensor(np_data, dtype=torch.float32).to(device), torch.tensor(np_label, dtype=torch.long).to(device)
