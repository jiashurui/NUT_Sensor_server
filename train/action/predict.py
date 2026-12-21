"""学生 Transformer 推理；实时服务只启用动作和方向。"""
from dataclasses import dataclass

import numpy as np
import torch

from transformer.transformer import TransformerClassifier
from project_paths import MODEL_DIR
from utils.constant import Constant


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    d_model: int
    nhead: int
    labels: dict


MODEL_SPECS = {
    'action': ModelSpec('Transformer_ACTION.pth', 128, 4, Constant.label_map.action_map_jp),
    'direction': ModelSpec('Transformer_DIRECTION.pth', 512, 8, Constant.sub_label_split.direction_map_jp),
    'raise_hand': ModelSpec('Transformer_RAISE_HAND.pth', 512, 8, Constant.sub_label_split.raise_hand_map_jp),
}


# 举手规格保留给独立训练/推理脚本，实时服务不加载或调用该模型。
ACTIVE_TASKS = ('action', 'direction')


def load_classifier(spec, device):
    model = TransformerClassifier(
        input_dim=6, output_dim=len(spec.labels), d_model=spec.d_model,
        transformer_layers=3, nhead=spec.nhead, dropout=0.1,
    ).to(device)
    state = torch.load(MODEL_DIR / spec.filename, map_location=device, weights_only=True)
    # 历史方向/举手权重使用 nn.Linear；当前是 Linear + Dropout。
    # eval 模式下计算一致，仅适配 fc1..fc4 的参数路径，随后严格加载。
    for layer in ('fc1', 'fc2', 'fc3', 'fc4'):
        for param in ('weight', 'bias'):
            old_key = f'{layer}.{param}'
            if old_key in state:
                new_key = f'{layer}.0.{param}'
                if new_key in state:
                    raise ValueError(f'{spec.filename}: duplicate classifier parameter {new_key}')
                state[new_key] = state.pop(old_key)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


class ActionPredictor:
    def __init__(self, device=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.models = {name: load_classifier(MODEL_SPECS[name], self.device) for name in ACTIVE_TASKS}

    @torch.inference_mode()
    def predict(self, sensor_data):
        data = np.asarray(sensor_data, dtype=np.float32)
        if data.ndim != 2 or data.shape[0] != 20 or data.shape[1] < 6:
            raise ValueError('Expected 20 sensor samples with at least 6 features per sample')
        if not np.isfinite(data[:, :6]).all():
            raise ValueError('Sensor data contains non-finite values')
        inputs = torch.as_tensor(data[:, :6], device=self.device).unsqueeze(0)
        return {
            name: MODEL_SPECS[name].labels[model(inputs).argmax(dim=1).item()]
            for name, model in self.models.items()
        }
