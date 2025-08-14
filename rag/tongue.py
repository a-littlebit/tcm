# tongue.py

import os
import sys

if __name__ == '__main__':
    sys.path.append(os.path.dirname(__file__))
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
import json
from PIL import Image
from torchvision import transforms, models
from sklearn.metrics.pairwise import cosine_similarity
from typing import IO

from graphapi import get_symptoms_by_names, Graph

if __name__ == '__main__':
    from common import dispatch_gpu
else:
    from .common import dispatch_gpu

# === 配置参数 ===
def tonguepath(suffix):
    return os.path.join(os.path.dirname(__file__), '../model/tongue', suffix)


def embpath(suffix):
    return os.path.join(tonguepath('emb'), suffix)


def temppath(suffix):
    return os.path.join(os.path.dirname(__file__), '../temp', suffix)


ENCODER_PATH = embpath("image_encoder.pth")
FEATURES_PATH = embpath("features_from_tjsonl.npy")
PATHS_PATH = embpath("paths_from_tjsonl.json")
TRAIN_LABEL_JSONL = embpath("train4.jsonl")

IMAGE_SIZE = 224
DEVICE = dispatch_gpu("舌象识别")

# === 初始化逻辑 ===
_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
])

def _load_model():
    base = models.resnet50(weights=None)
    base.fc = torch.nn.Sequential(
        torch.nn.Linear(base.fc.in_features, 512),
        torch.nn.ReLU()
    )
    base.load_state_dict(torch.load(ENCODER_PATH, map_location=DEVICE), strict=False)
    base.eval()
    base.to(DEVICE)
    return base


_model = _load_model()
_db_features = np.load(FEATURES_PATH)
_db_paths = json.load(open(PATHS_PATH))

_label_map = {}
with open(TRAIN_LABEL_JSONL, "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        _label_map[tonguepath(obj["image_path"])] = obj["labels"]


def predict_image_labels(image_path: str | IO, threshold: float = 0.7, top_k: int = 2) -> list:
    """
    输入图像路径，返回 top_k 最相似图像的综合标签（去重）
    """
    image = Image.open(image_path).convert("RGB")
    image = _transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        vec = _model(image).cpu().numpy()

    sims = cosine_similarity(vec, _db_features)[0]
    top_indices = sims.argsort()[::-1][:top_k]
    sim_indices = np.where(sims >= threshold)[0]
    indices = np.intersect1d(top_indices, sim_indices)

    seen_labels = set()
    result_labels = []
    for idx in indices:
        path = tonguepath(_db_paths[idx])
        labels = _label_map.get(path, [])
        for label in labels:
            if label not in seen_labels:
                seen_labels.add(label)
                result_labels.append(label)
    return result_labels


label_map = {
    "舌淡白": ["口唇舌淡而白", "舌淡", "舌质淡"],
    "舌尖边红": ["舌胎边红"],
    "瘀点，瘀斑": ["边有瘀斑", "舌赤瘀斑", "舌苔花白"],
    "舌裂纹": ["裂纹舌"],
    "苔厚": ["舌苔满布厚如积粉"],
    "苔黄": ["舌苔黄", "舌苔焦黄"],
    "舌白苔厚腻": ["舌苔白厚", "舌苔白腻", "舌苔白"],
    "舌红苔厚腻": ["舌苔满布厚如积粉", "舌红", "舌绛", "舌红苔白腻"],
    "舌红苔黄厚腻": ["舌苔黄腻", "舌苔滑腻而黄", "舌红", "舌苔黄", "舌苔焦黄", "舌红苔黄垢腻"],
    "紫舌苔": ["舌紫暗", "舌色紫绛"],
    "地图舌苔": ["边有瘀斑", "舌赤瘀斑", "舌苔花白"],
    "黑舌苔": ["舌苔焦黑", "舌黑", "舌苔黧黑"]
}

def map_labels(labels: list[str]) -> list[str]:
    result = []
    for label in labels:
        result.extend(label_map.get(label, [label]))
    return result


def get_symptoms_by_tongue_labels(g: Graph, labels: list[str]) -> list[dict]:
    return get_symptoms_by_names(g, map_labels(labels))


if __name__ == '__main__':
    from symtom_match import get_matched_symptoms

    test_image = temppath('778_1.jpg')
    labels = predict_image_labels(test_image)
    print('labels', labels)

    symptoms = get_matched_symptoms(labels)
    print('symptoms', symptoms)

