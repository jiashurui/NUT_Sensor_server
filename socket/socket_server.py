import socket
import struct
import sys
import traceback
from pathlib import Path

# 允许从任意工作目录直接启动。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datetime import datetime

import numpy as np

from train.action.predict import ActionPredictor
from utils.config_utils import get_value_from_config
from utils.show import real_time_show_phone_data

# IP & Port
HOST = get_value_from_config('ip')
PORT = 8081
seq_length = 20
show_size = -1 * seq_length * 8


# receive sensor data from client
def receive_data(conn, data_size):
    data = b''
    while len(data) < data_size:
        try:
            packet = conn.recv(data_size - len(data))
            if not packet:
                # client lose connection
                return None
            data += packet
        except ConnectionResetError:
            print("Client forcibly closed the connection.")
            return None
        except Exception as e:
            print(f"Error receiving data: {e}")
            return None
    return data


def start_server():
    # 启动时严格加载动作和方向两个模型，每一帧复用，缺失权重时直接报告错误。
    predictor = ActionPredictor()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
        # 绑定地址和端口
        server_socket.bind((HOST, PORT))

        # 开始监听连接，允许的最大连接数为5
        server_socket.listen(5)
        print(f"Server started at {HOST}:{PORT}, waiting for connections...")

        # 保留最近 8 个窗口的加速度用于绘图
        all_data = np.zeros((seq_length, 3), np.float32)
        while True:
            conn, addr = server_socket.accept()  # 等待客户端连接
            with conn:
                print(f"Connected by {addr}")
                try:
                    while True:
                        # 定义预期的字节数 (20 行, 9 列，每个 float 4 字节)
                        data_size = 9 * seq_length * 4

                        # 调用接收函数
                        data = receive_data(conn, data_size)

                        if data is None:
                            print("Connection lost or no data received.")
                            break  # 结束当前客户端的处理，等待下一个客户端

                        # 检查接收的数据长度是否匹配
                        if len(data) != data_size:
                            print(f"Expected {data_size} bytes but got {len(data)} bytes")
                            continue  # 打印日志，继续等待下一轮接收
                        print(f"Received data, time: {datetime.now()}")

                        # 将字节流解析为 float[] (确保使用与客户端一致的字节序)
                        float_array = struct.unpack(f'>{9 * seq_length}f', data)  # Big-endian 字节序

                        # 转换为二维数组（20 × 9）
                        float_matrix = np.array([list(float_array[i:i + 9]) for i in range(0, len(float_array), 9)])

                        # 拼接新数据到 `all_data`，保留最新的 160 行
                        all_data = np.vstack([all_data, float_matrix[:, :3]])[show_size:, :]

                        # 与学生模型训练保持一致：使用原始传感器数据，不做坐标变换。
                        predictions = predictor.predict(float_matrix)
                        real_time_show_phone_data(all_data, predictions)

                except Exception as e:
                    print(f"Error handling connection from {addr}: {e}")
                    traceback.print_exc()
                finally:
                    print(f"Connection with {addr} closed.")


if __name__ == '__main__':
    start_server()
