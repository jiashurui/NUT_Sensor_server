# 学生训练数据使用的完整滑动窗口。


def slide_window2(input_list, window_size, stride_ratio):
    all_data = []

    stat_point = 0
    end_point = stat_point + window_size
    stride = int(window_size * stride_ratio)
    if stride <= 0:
        raise ValueError("stride must be positive; check window_size and stride_ratio")

    while end_point <= len(input_list):
        all_data.append(input_list[stat_point: end_point])
        stat_point += stride
        end_point += stride

    return all_data

