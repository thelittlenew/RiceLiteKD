#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
RiceSEG 二分类分割微调脚本（支持 4 种起点）
==============================================

核心逻辑：无论加载哪种权重，默认都走完整训练流程（默认 120 轮）。
--eval_only 是一个独立开关，仅用于"加载权重后纯评估、不训练"。

支持的权重来源（四选一，优先级如下）：
  A. --pretrained_pth          : Stage2 完整分割模型（backbone + adapter + head）
  B. --official_backbone_pth   : 官方预训练 DINOv3 backbone
  C. --stage1_teacher_pth      : Stage1 SSL 训练出的 teacher backbone
  D. --stage1_student_pth      : Stage1 SSL 训练出的 student backbone

用法示例：
  # 1. 从官方预训练 DINOv3 backbone 开始训练
  python train_riceseg_finetune_v2.py --official_backbone_pth ./dinov3_vits16_pretrain_lvd1689m-08c60483.pth --output_dir ./output_from_official_CVRP

  # 2. 从 Stage2 完整模型权重继续微调
  python train_riceseg_finetune_v2.py --pretrained_pth ./RicePanicle_Pseudo_DINOv3S_Mask2Former_teacher/checkpoints/best_panicle_iou_model_only.pth --output_dir ./CVRPtest/output_from_teacher_stage2_CVRP

  # 3. 从 Stage1 teacher backbone 开始训练
  python train_riceseg_finetune_v2.py --stage1_teacher_pth ./testresult/rice_dinov3s_teacher_backbone.pth --output_dir ./CVRPtest/output_from_stage1_teacher_CVRP

  # 4. 从 Stage1 student backbone 开始训练
  python train_riceseg_finetune_v2.py \
    --stage1_student_pth ./rice_dinov3s_student_backbone.pth \
    --train_image_dir ./RiceSEG/train/images \
    --train_mask_dir ./RiceSEG/train/masks \
    --test_image_dir ./RiceSEG/test/images \
    --test_mask_dir ./RiceSEG/test/masks \
    --epochs 120 \
    --output_dir ./output_from_stage1_student

  # 5. 仅评估模式
  python train_riceseg_finetune_v2.py \
    --pretrained_pth ./best_panicle_iou_model_only.pth \
    --test_image_dir ./RiceSEG/test/images \
    --test_mask_dir ./RiceSEG/test/masks \
    --eval_only \
    --output_dir ./output_eval
"""

import argparse
import json
import math
import os
import random
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageFile
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

try:
    import albumentations as A
except ImportError:
    A = None

ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore")

# =============================================================================
# Config
# =============================================================================

CLASS_NAMES = ["Background", "Panicle"]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
LABEL_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class TrainConfig:
    train_image_dir: str = r"/home/user2/Documents/workplace/data/CVRP_field/train/images"
    train_mask_dir: str = r"/home/user2/Documents/workplace/data/CVRP_field/train/masks"
    test_image_dir: str = r"/home/user2/Documents/workplace/data/CVRP_field/test/images"
    test_mask_dir: str = r"/home/user2/Documents/workplace/data/CVRP_field/test/masks"
    pretrained_pth: str = r"/home/user2/Documents/workplace/best_panicle_iou_model_only.pth"
    official_backbone_pth: Optional[str] = None
    stage1_teacher_pth: Optional[str] = None
    stage1_student_pth: Optional[str] = None
    eval_only: bool = False
    output_dir: str = r"/home/user2/Documents/workplace/output_CVRP_field_finetune"
    image_size: int = 512
    patch_size: int = 16
    num_classes: int = 2
    ignore_index: int = 255
    epochs: int = 120
    batch_size: int = 16
    num_workers: int = 12
    save_only_best: bool = True  # only keep best_miou/best_panicle_iou model_only weights (no per-epoch ckpt/last/best-full)
    lr_backbone: float = 1e-5
    lr_head: float = 1e-4
    min_lr_ratio: float = 0.01
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    warmup_epochs: int = 2
    freeze_backbone_epochs: int = 2
    amp: str = "fp16"
    seed: int = 42
    ce_weight: float = 0.0
    dice_weight: float = 2.0
    use_class_weights: bool = True
    class_weight_max: float = 5.0
    hflip_prob: float = 0.5
    vflip_prob: float = 0.3
    rotate90_prob: float = 0.3
    color_jitter_prob: float = 0.5
    blur_prob: float = 0.10
    use_albumentations: bool = True
    save_every: int = 5
    val_ratio: float = 0.1
    resume: Optional[str] = "auto"
    continue_epochs: int = 20
    skip_bad_files: bool = True
    bad_file_log: str = "bad_files.txt"


# =============================================================================
# Utilities
# =============================================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(obj, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def append_jsonl(obj, path: str) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def set_requires_grad(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


def cosine_lr(base_lr: float, min_lr: float, epoch: int, max_epoch: int, warmup_epochs: int = 0) -> float:
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        return base_lr * epoch / warmup_epochs
    progress = (epoch - warmup_epochs) / max(max_epoch - warmup_epochs, 1)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# =============================================================================
# Dataset
# =============================================================================

def read_image_pil_or_cv2(path: str, mode: str = "rgb") -> np.ndarray:
    try:
        if mode == "rgb":
            return np.array(Image.open(path).convert("RGB"))
        img = Image.open(path)
        return np.array(img)
    except Exception as pil_e:
        try:
            if mode == "rgb":
                arr = cv2.imread(path, cv2.IMREAD_COLOR)
                if arr is None:
                    raise RuntimeError("cv2.imread returned None")
                return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if arr is None:
                raise RuntimeError("cv2.imread returned None")
            if arr.ndim == 3 and arr.shape[2] >= 3:
                arr = arr[:, :, :3]
            return arr
        except Exception as cv_e:
            raise RuntimeError(f"无法读取文件: {path}\nPIL: {repr(pil_e)}\ncv2: {repr(cv_e)}")


def normalize_label_array(arr: np.ndarray, num_classes: int, ignore_index: int, path: str = "") -> np.ndarray:
    if arr.ndim == 3:
        rgb = arr[..., :3].astype(np.float32)
        if rgb.shape[2] >= 3 and np.all(rgb[..., 0] == rgb[..., 1]) and np.all(rgb[..., 0] == rgb[..., 2]):
            return normalize_label_array(rgb[..., 0], num_classes, ignore_index, path)
        lab = (np.max(rgb, axis=-1) > 0).astype(np.int64)
        return lab
    if arr.ndim != 2:
        raise RuntimeError(f"label 维度异常: {arr.shape}，文件: {path}")
    arr = arr.astype(np.float32)
    uniq = np.unique(arr)
    if uniq.size == 1 and float(uniq[0]) == 0.0:
        return np.zeros_like(arr, dtype=np.int64)
    if np.all(np.isin(uniq, [0, 1])):
        return (arr > 0).astype(np.int64)
    if np.all(np.isin(uniq, [0, 255])):
        return (arr > 0).astype(np.int64)
    return (arr > 0).astype(np.int64)


def validate_and_filter_pairs(pairs: List[Tuple[str, str]], cfg: TrainConfig, split_name: str) -> List[Tuple[str, str]]:
    if not cfg.skip_bad_files:
        return pairs
    good = []
    bad_lines = []
    print(f"[Dataset] 检查 {split_name} 可读性 ...")
    for img_path, lab_path in tqdm(pairs, desc=f"Validate-{split_name}", leave=False):
        try:
            _ = read_image_pil_or_cv2(img_path, mode="rgb")
            lab = read_image_pil_or_cv2(lab_path, mode="label")
            _ = normalize_label_array(lab, cfg.num_classes, cfg.ignore_index, lab_path)
            good.append((img_path, lab_path))
        except Exception as e:
            bad_lines.append(f"[{split_name}]\tIMG={img_path}\tLABEL={lab_path}\tERROR={str(e).replace(chr(10), ' | ')}")
    if bad_lines:
        ensure_dir(cfg.output_dir)
        log_path = os.path.join(cfg.output_dir, cfg.bad_file_log)
        with open(log_path, "a", encoding="utf-8") as f:
            for line in bad_lines:
                f.write(line + "\n")
        print(f"[Dataset] {split_name} 跳过坏样本: {len(bad_lines)}")
    print(f"[Dataset] {split_name} 可用样本: {len(good):,} / {len(pairs):,}")
    if len(good) == 0:
        raise RuntimeError(f"{split_name} 没有可用样本")
    return good


def build_stem_map(directory: str, exts: set) -> Dict[str, str]:
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"目录不存在: {directory}")
    d = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            d[p.stem] = str(p)
    return d


def _mask_to_image_stem_candidates(mask_stem: str) -> List[str]:
    candidates = [mask_stem]
    s = mask_stem
    for ext in IMG_EXTS:
        if s.lower().endswith(ext):
            candidates.append(s[: -len(ext)])
    suffixes = ["_mask", "-mask", "_label", "-label", "_pseudo", "-pseudo", "_pred", "-pred", "_panicle", "-panicle"]
    for base in list(candidates):
        low = base.lower()
        for suf in suffixes:
            if low.endswith(suf):
                candidates.append(base[: -len(suf)])
    out = []
    seen = set()
    for c in candidates:
        if c and c not in seen:
            out.append(c)
            seen.add(c)
    return out


def build_pairs(rgb_dir: str, label_dir: str) -> List[Tuple[str, str]]:
    rgb_map_raw = build_stem_map(rgb_dir, IMG_EXTS)
    lab_map = build_stem_map(label_dir, LABEL_EXTS)
    rgb_map = {k.lower(): v for k, v in rgb_map_raw.items()}
    pairs = []
    missing_img = 0
    used_img_stems = set()
    for mask_stem, lab_path in sorted(lab_map.items()):
        img_path = None
        matched_key = None
        for cand in _mask_to_image_stem_candidates(mask_stem):
            key = cand.lower()
            if key in rgb_map:
                img_path = rgb_map[key]
                matched_key = key
                break
        if img_path is None:
            missing_img += 1
            continue
        pairs.append((img_path, lab_path))
        used_img_stems.add(matched_key)
    extra_rgb = len(set(rgb_map.keys()) - used_img_stems)
    print(f"[Dataset] mask-first: masks={len(lab_map):,}, images={len(rgb_map):,}, pairs={len(pairs):,}")
    if missing_img > 0:
        print(f"[Dataset] {missing_img:,} 个 mask 无对应原图，已跳过")
    if extra_rgb > 0:
        print(f"[Dataset] {extra_rgb:,} 张原图无 mask，不参与训练")
    if len(pairs) == 0:
        raise RuntimeError(f"无匹配 image/mask 对")
    return pairs


def split_pairs(pairs: List[Tuple[str, str]], val_ratio: float, seed: int) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    if val_ratio is None or val_ratio <= 0 or len(pairs) < 2:
        return pairs, pairs
    rng = random.Random(seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * val_ratio)))
    n_val = min(n_val, len(shuffled) - 1)
    return shuffled[n_val:], shuffled[:n_val]


def build_albumentations_transform(cfg: TrainConfig):
    if A is None:
        raise ImportError("请安装 albumentations: pip install albumentations")
    transforms_list = [
        A.HorizontalFlip(p=cfg.hflip_prob),
        A.VerticalFlip(p=cfg.vflip_prob),
        A.RandomRotate90(p=cfg.rotate90_prob),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.20, contrast_limit=0.20, p=1.0),
            A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=10, val_shift_limit=10, p=1.0),
            A.RGBShift(r_shift_limit=8, g_shift_limit=8, b_shift_limit=8, p=1.0),
        ], p=cfg.color_jitter_prob),
        A.GaussianBlur(blur_limit=(3, 3), p=cfg.blur_prob),
    ]
    return A.Compose(transforms_list)


class RiceSEGDataset(Dataset):
    def __init__(self, rgb_dir: str, label_dir: str, cfg: TrainConfig, train: bool = True,
                 pairs: Optional[List[Tuple[str, str]]] = None, already_validated: bool = False):
        self.cfg = cfg
        self.train = train
        if pairs is None:
            self.pairs = build_pairs(rgb_dir, label_dir)
        else:
            self.pairs = list(pairs)
        if not already_validated:
            self.pairs = validate_and_filter_pairs(self.pairs, cfg, "train" if train else "test")
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.albu_transform = build_albumentations_transform(cfg) if (train and cfg.use_albumentations) else None
        print(f"[Dataset] {'train' if train else 'test'} samples: {len(self.pairs):,}")

    def __len__(self) -> int:
        return len(self.pairs)

    def _read_rgb(self, path: str) -> np.ndarray:
        arr = read_image_pil_or_cv2(path, mode="rgb")
        if arr.shape[:2] != (self.cfg.image_size, self.cfg.image_size):
            arr = cv2.resize(arr, (self.cfg.image_size, self.cfg.image_size), interpolation=cv2.INTER_LINEAR)
        return arr

    def _read_label(self, path: str) -> np.ndarray:
        arr = read_image_pil_or_cv2(path, mode="label")
        arr = normalize_label_array(arr, self.cfg.num_classes, self.cfg.ignore_index, path)
        if arr.shape[:2] != (self.cfg.image_size, self.cfg.image_size):
            arr = cv2.resize(arr, (self.cfg.image_size, self.cfg.image_size), interpolation=cv2.INTER_NEAREST)
        return arr

    def _augment(self, img: np.ndarray, lab: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.albu_transform is None:
            return img, lab
        aug = self.albu_transform(image=img, mask=lab)
        return np.ascontiguousarray(aug["image"]), np.ascontiguousarray(aug["mask"]).astype(np.int64)

    def __getitem__(self, idx: int):
        last_err = None
        for _ in range(5):
            img_path, lab_path = self.pairs[idx]
            try:
                img = self._read_rgb(img_path)
                lab = self._read_label(lab_path)
                if self.train:
                    img, lab = self._augment(img, lab)
                img = img.astype(np.float32) / 255.0
                img = (img - self.mean) / self.std
                img_t = torch.from_numpy(img).permute(2, 0, 1).float()
                lab_t = torch.from_numpy(lab).long()
                return img_t, lab_t, os.path.basename(img_path)
            except Exception as e:
                last_err = e
                idx = random.randint(0, len(self.pairs) - 1)
        raise RuntimeError(f"连续读取失败: {last_err}")


@torch.no_grad()
def compute_class_weights(label_dir: str, num_classes: int, ignore_index: int,
                          max_weight: float = 5.0, pairs: Optional[List[Tuple[str, str]]] = None) -> torch.Tensor:
    print("[ClassWeights] 统计类别频率 ...")
    counts = np.zeros(num_classes, dtype=np.float64)
    files = [Path(lab_path) for _, lab_path in pairs] if pairs else []
    if not files:
        for p in Path(label_dir).rglob("*"):
            if p.is_file() and p.suffix.lower() in LABEL_EXTS:
                files.append(p)
    bad = []
    for p in tqdm(files, desc="ClassWeights", leave=False):
        try:
            arr = read_image_pil_or_cv2(str(p), mode="label")
            arr = normalize_label_array(arr, num_classes, ignore_index, str(p))
        except Exception:
            bad.append(str(p))
            continue
        mask = (arr != ignore_index) & (arr >= 0) & (arr < num_classes)
        if mask.any():
            counts += np.bincount(arr[mask].reshape(-1), minlength=num_classes)[:num_classes]
    freq = counts / max(counts.sum(), 1.0)
    nonzero = freq[freq > 0]
    if len(nonzero) == 0:
        return torch.ones(num_classes)
    median = np.median(nonzero)
    weights = np.ones(num_classes, dtype=np.float32)
    for c in range(num_classes):
        weights[c] = float(median / freq[c]) if freq[c] > 0 else 0.0
    weights = np.clip(weights, 0.2, max_weight)
    pos = weights > 0
    weights[pos] = weights[pos] / weights[pos].mean()
    print("[ClassWeights] counts:", counts.astype(np.int64).tolist())
    print("[ClassWeights] weights:", [round(float(x), 4) for x in weights.tolist()])
    return torch.from_numpy(weights.astype(np.float32))

# =============================================================================
# Model
# =============================================================================

class RawLayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1.0):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim) * init_values)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class RawPatchEmbed(nn.Module):
    def __init__(self, in_chans: int = 3, embed_dim: int = 384, patch_size: int = 16):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.patch_size = patch_size
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)


class RawMlp(nn.Module):
    def __init__(self, dim: int = 384, hidden_dim: int = 1536, bias: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim, bias=bias)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def _rope_rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope_patch_tokens(q, k, sin, cos):
    num_patches = sin.shape[-2]
    prefix = q.shape[-2] - num_patches
    q_prefix, q_patch = q[:, :, :prefix, :], q[:, :, prefix:, :]
    k_prefix, k_patch = k[:, :, :prefix, :], k[:, :, prefix:, :]
    q_patch = (q_patch * cos) + (_rope_rotate_half(q_patch) * sin)
    k_patch = (k_patch * cos) + (_rope_rotate_half(k_patch) * sin)
    return torch.cat([q_prefix, q_patch], dim=-2), torch.cat([k_prefix, k_patch], dim=-2)


class RawSelfAttention(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6, qkv_bias: bool = True, proj_bias: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
    def forward(self, x, rope=None):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = torch.unbind(qkv, dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if rope is not None:
            sin, cos = rope
            q_dtype, k_dtype = q.dtype, k.dtype
            q, k = _apply_rope_patch_tokens(q.float(), k.float(), sin.float(), cos.float())
            q, k = q.to(q_dtype), k.to(k_dtype)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        x = x.transpose(1, 2).reshape(b, n, c)
        return self.proj(x)


class RawBlock(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6, mlp_ratio: float = 4.0, layer_scale: float = 1.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = RawSelfAttention(dim=dim, num_heads=num_heads)
        self.ls1 = RawLayerScale(dim, init_values=layer_scale)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = RawMlp(dim=dim, hidden_dim=int(dim * mlp_ratio))
        self.ls2 = RawLayerScale(dim, init_values=layer_scale)
    def forward(self, x, rope=None):
        x = x + self.ls1(self.attn(self.norm1(x), rope=rope))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class RawDINOv3Small16(nn.Module):
    def __init__(self, image_size: int = 512, patch_size: int = 16, num_register_tokens: int = 4):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=384, embed_dim=384, patch_size=patch_size,
            num_register_tokens=num_register_tokens, image_size=image_size,
            num_hidden_layers=12, num_attention_heads=6,
        )
        self.num_features = 384
        self.embed_dim = 384
        self.patch_size = patch_size
        self.n_storage_tokens = num_register_tokens
        self.patch_embed = RawPatchEmbed(3, 384, patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 384))
        self.storage_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, 384))
        self.mask_token = nn.Parameter(torch.zeros(1, 384))
        self.blocks = nn.ModuleList([RawBlock(384, 6, 4.0, 1.0) for _ in range(12)])
        self.norm = nn.LayerNorm(384, eps=1e-6)
        self.head = nn.Identity()
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.storage_tokens, std=0.02)
        nn.init.zeros_(self.mask_token)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
                    nn.init.uniform_(m.bias, -1 / math.sqrt(fan_in), 1 / math.sqrt(fan_in))
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _rope(self, h_patches, w_patches, device, dtype):
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        y = torch.arange(0.5, h_patches, device=device, dtype=torch.float32) / h_patches
        x = torch.arange(0.5, w_patches, device=device, dtype=torch.float32) / w_patches
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        coords = torch.stack([yy, xx], dim=-1).reshape(-1, 2) * 2.0 - 1.0
        inv_freq = 1.0 / (100.0 ** torch.arange(0, 1, 4 / head_dim, device=device, dtype=torch.float32))
        angles = 2.0 * math.pi * coords[:, :, None] * inv_freq[None, None, :]
        angles = angles.flatten(1, 2).repeat(1, 2)
        sin = torch.sin(angles)[None, None, :, :].to(dtype=dtype)
        cos = torch.cos(angles)[None, None, :, :].to(dtype=dtype)
        return sin, cos

    def forward_tokens(self, pixel_values, return_layers=(2, 5, 8, 11)):
        x = pixel_values
        b, _, h, w = x.shape
        gh, gw = h // self.patch_size, w // self.patch_size
        patch_tokens = self.patch_embed(x)
        cls = self.cls_token.to(patch_tokens.dtype).expand(b, -1, -1)
        storage = self.storage_tokens.to(patch_tokens.dtype).expand(b, -1, -1)
        tokens = torch.cat([cls, storage, patch_tokens], dim=1)
        rope = self._rope(gh, gw, x.device, tokens.dtype)
        outs = []
        return_layers = set(return_layers)
        for i, blk in enumerate(self.blocks):
            tokens = blk(tokens, rope=rope)
            if i in return_layers:
                t = self.norm(tokens)
                p = t[:, -gh * gw:, :]
                fmap = p.transpose(1, 2).reshape(b, self.embed_dim, gh, gw).contiguous()
                outs.append(fmap)
        return outs

    def forward(self, pixel_values=None, return_dict=True, **kwargs):
        feats = self.forward_tokens(pixel_values, return_layers=(11,))
        fmap = feats[-1]
        b, c, h, w = fmap.shape
        tokens = fmap.flatten(2).transpose(1, 2)
        cls = tokens.mean(dim=1, keepdim=True)
        all_tokens = torch.cat([cls, tokens], dim=1)
        if return_dict:
            return SimpleNamespace(last_hidden_state=all_tokens, pooler_output=cls[:, 0])
        return (all_tokens, cls[:, 0])


class ConvGNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, stride=1, groups=8, dropout=0.0):
        super().__init__()
        pad = k // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=stride, padding=pad, bias=False)
        self.norm = nn.GroupNorm(num_groups=min(groups, out_ch), num_channels=out_ch)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
    def forward(self, x):
        return self.drop(self.act(self.norm(self.conv(x))))


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3):
        super().__init__()
        layers = []
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            out_dim = output_dim if i == num_layers - 1 else hidden_dim
            layers.append(nn.Linear(in_dim, out_dim))
            if i < num_layers - 1:
                layers.append(nn.GELU())
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)


class PositionEmbeddingSine2D(nn.Module):
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=True):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = 2 * math.pi
    def forward(self, x):
        b, _, h, w = x.shape
        device = x.device
        y_embed = torch.arange(h, device=device, dtype=torch.float32).unsqueeze(1).repeat(1, w)
        x_embed = torch.arange(w, device=device, dtype=torch.float32).unsqueeze(0).repeat(h, 1)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (h - 1 + eps) * self.scale
            x_embed = x_embed / (w - 1 + eps) * self.scale
        dim_t = torch.arange(self.num_pos_feats, device=device, dtype=torch.float32)
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / self.num_pos_feats)
        pos_x = x_embed[:, :, None] / dim_t
        pos_y = y_embed[:, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
        pos = torch.cat((pos_y, pos_x), dim=2).permute(2, 0, 1).unsqueeze(0).repeat(b, 1, 1, 1)
        return pos.to(dtype=x.dtype)


class SpatialPriorModule(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        self.stem = nn.Sequential(
            ConvGNAct(3, 64, k=7, stride=2),
            ConvGNAct(64, 64, k=3, stride=1),
        )
        self.p2 = nn.Sequential(ConvGNAct(64, out_dim, k=3, stride=2), ConvGNAct(out_dim, out_dim, k=3))
        self.p3 = nn.Sequential(ConvGNAct(out_dim, out_dim, k=3, stride=2), ConvGNAct(out_dim, out_dim, k=3))
        self.p4 = nn.Sequential(ConvGNAct(out_dim, out_dim, k=3, stride=2), ConvGNAct(out_dim, out_dim, k=3))
        self.p5 = nn.Sequential(ConvGNAct(out_dim, out_dim, k=3, stride=2), ConvGNAct(out_dim, out_dim, k=3))
    def forward(self, x):
        x = self.stem(x)
        return [self.p2(x), self.p3(self.p2(x)), self.p4(self.p3(self.p2(x))), self.p5(self.p4(self.p3(self.p2(x))))]


class ViTAdapterLite(nn.Module):
    def __init__(self, vit_dim=384, adapter_dim=128, dropout=0.05):
        super().__init__()
        self.spm = SpatialPriorModule(out_dim=adapter_dim)
        self.vit_proj = nn.ModuleList([
            nn.Sequential(nn.Conv2d(vit_dim, adapter_dim, 1, bias=False), nn.GroupNorm(8, adapter_dim), nn.GELU())
            for _ in range(4)
        ])
        self.gamma = nn.Parameter(torch.ones(4) * 0.5)
        self.lateral = nn.ModuleList([nn.Conv2d(adapter_dim, adapter_dim, 1) for _ in range(4)])
        self.smooth = nn.ModuleList([ConvGNAct(adapter_dim, adapter_dim, k=3, dropout=dropout) for _ in range(4)])
    def forward(self, image, vit_feats):
        priors = self.spm(image)
        out = []
        for i, (prior, vf) in enumerate(zip(priors, vit_feats)):
            v = self.vit_proj[i](vf)
            if v.shape[-2:] != prior.shape[-2:]:
                v = F.interpolate(v, size=prior.shape[-2:], mode="bilinear", align_corners=False)
            out.append(prior + self.gamma[i].to(dtype=prior.dtype) * v)
        p2, p3, p4, p5 = [self.lateral[i](out[i]) for i in range(4)]
        p4 = p4 + F.interpolate(p5, size=p4.shape[-2:], mode="bilinear", align_corners=False)
        p3 = p3 + F.interpolate(p4, size=p3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = p2 + F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        return [self.smooth[0](p2), self.smooth[1](p3), self.smooth[2](p4), self.smooth[3](p5)]


class MultiScaleMask2FormerStyleHead(nn.Module):
    def __init__(self, in_dim=128, pixel_dim=128, num_classes=2, num_queries=100,
                 nheads=8, dec_layers=6, dim_feedforward=512, dropout=0.10, aux_pixel_weight=0.40):
        super().__init__()
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.aux_pixel_weight = aux_pixel_weight
        self.proj = nn.ModuleList([
            nn.Sequential(nn.Conv2d(in_dim, pixel_dim, 1, bias=False), nn.GroupNorm(8, pixel_dim), nn.GELU())
            for _ in range(4)
        ])
        self.mask_fuse = nn.Sequential(
            ConvGNAct(pixel_dim, pixel_dim, k=3, dropout=dropout),
            ConvGNAct(pixel_dim, pixel_dim, k=3, dropout=dropout),
            nn.Conv2d(pixel_dim, pixel_dim, kernel_size=1),
        )
        self.memory_fuse = nn.Sequential(
            ConvGNAct(pixel_dim * 3, pixel_dim, k=3, dropout=dropout),
            ConvGNAct(pixel_dim, pixel_dim, k=3, dropout=dropout),
        )
        self.aux_pixel_head = nn.Sequential(
            ConvGNAct(pixel_dim, pixel_dim, k=3, dropout=dropout),
            nn.Conv2d(pixel_dim, num_classes, kernel_size=1),
        )
        self.query_embed = nn.Embedding(num_queries, pixel_dim)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=pixel_dim, nhead=nheads, dim_feedforward=dim_feedforward,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=dec_layers)
        self.position_embed = PositionEmbeddingSine2D(num_pos_feats=pixel_dim // 2)
        self.class_embed = nn.Linear(pixel_dim, num_classes + 1)
        self.mask_embed = MLP(pixel_dim, pixel_dim, pixel_dim, num_layers=3)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.query_embed.weight, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, feats):
        p2, p3, p4, p5 = [proj(f) for proj, f in zip(self.proj, feats)]
        mask_feat = self.mask_fuse(p2)
        p4_up = F.interpolate(p4, size=p3.shape[-2:], mode="bilinear", align_corners=False)
        p5_up = F.interpolate(p5, size=p3.shape[-2:], mode="bilinear", align_corners=False)
        memory_map = self.memory_fuse(torch.cat([p3, p4_up, p5_up], dim=1))
        b, d, h, w = memory_map.shape
        pos = self.position_embed(memory_map)
        memory = (memory_map + pos).flatten(2).transpose(1, 2).contiguous()
        queries = self.query_embed.weight.unsqueeze(0).expand(b, -1, -1)
        hs = self.transformer_decoder(tgt=queries, memory=memory)
        class_logits = self.class_embed(hs)
        mask_embed = self.mask_embed(hs)
        mask_logits = torch.einsum("bqd,bdhw->bqhw", mask_embed, mask_feat)
        class_prob = F.softmax(class_logits, dim=-1)[..., :self.num_classes]
        mask_prob = torch.sigmoid(mask_logits)
        sem_prob = torch.einsum("bqc,bqhw->bchw", class_prob, mask_prob)
        sem_logits = torch.log(sem_prob.clamp(min=1e-6, max=1.0))
        aux_logits = self.aux_pixel_head(mask_feat)
        return sem_logits + self.aux_pixel_weight * aux_logits


class DINOv3SegmentationModel(nn.Module):
    def __init__(self, backbone, num_classes=2, return_layers=(2, 5, 8, 11), num_queries=100):
        super().__init__()
        self.backbone = backbone
        self.return_layers = tuple(return_layers)
        self.adapter = ViTAdapterLite(vit_dim=384, adapter_dim=128, dropout=0.05)
        self.decoder = MultiScaleMask2FormerStyleHead(
            in_dim=128, pixel_dim=128, num_classes=num_classes, num_queries=num_queries,
            nheads=8, dec_layers=6, dim_feedforward=512, dropout=0.10, aux_pixel_weight=0.40,
        )
    def forward(self, x):
        vit_feats = self.backbone.forward_tokens(x, return_layers=self.return_layers)
        pyramid_feats = self.adapter(x, vit_feats)
        return self.decoder(pyramid_feats)

# =============================================================================
# Loss & Metrics
# =============================================================================

class MultiClassDiceLoss(nn.Module):
    def __init__(self, num_classes, ignore_index=255, smooth=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth
    def forward(self, logits, target):
        valid = target != self.ignore_index
        target_safe = torch.where(valid, target, torch.zeros_like(target))
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(target_safe, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        valid_f = valid.unsqueeze(1).float()
        probs = probs * valid_f
        one_hot = one_hot * valid_f
        dims = (0, 2, 3)
        inter = (probs * one_hot).sum(dims)
        denom = probs.sum(dims) + one_hot.sum(dims)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


@torch.no_grad()
def update_confusion_matrix(conf, pred, target, num_classes, ignore_index):
    mask = (target != ignore_index) & (target >= 0) & (target < num_classes)
    if not np.any(mask):
        return
    t = target[mask].astype(np.int64)
    p = pred[mask].astype(np.int64)
    p = np.clip(p, 0, num_classes - 1)
    inds = num_classes * t + p
    conf += np.bincount(inds, minlength=num_classes ** 2).reshape(num_classes, num_classes)


@torch.no_grad()
def compute_metrics_from_conf(conf):
    tp = np.diag(conf).astype(np.float64)
    row = conf.sum(axis=1).astype(np.float64)
    col = conf.sum(axis=0).astype(np.float64)
    union = row + col - tp
    iou = tp / np.maximum(union, 1.0)
    dice = 2.0 * tp / np.maximum(row + col, 1.0)
    acc = tp.sum() / max(conf.sum(), 1.0)
    valid_cls = np.ones_like(row, dtype=bool)
    miou = float(iou[valid_cls].mean()) if valid_cls.any() else 0.0
    mdice = float(dice[valid_cls].mean()) if valid_cls.any() else 0.0
    return {
        "pixel_acc": float(acc), "miou": miou, "mdice": mdice,
        "class_iou": [float(x) for x in iou.tolist()],
        "class_dice": [float(x) for x in dice.tolist()],
        "foreground_iou": float(iou[1]) if len(iou) > 1 else 0.0,
        "foreground_dice": float(dice[1]) if len(dice) > 1 else 0.0,
        "panicle_iou": float(iou[1]) if len(iou) > 1 else 0.0,
        "panicle_dice": float(dice[1]) if len(dice) > 1 else 0.0,
    }


def format_metrics(metrics):
    return (f"mIoU={metrics['miou']:.5f}, mDice={metrics['mdice']:.5f}, PixAcc={metrics['pixel_acc']:.5f}, "
            f"FgIoU={metrics['panicle_iou']:.5f}, FgDice={metrics['panicle_dice']:.5f}")


# =============================================================================
# Train / Eval
# =============================================================================

def build_optimizer(model, cfg):
    backbone_params, head_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("backbone."):
            backbone_params.append(p)
        else:
            head_params.append(p)
    return torch.optim.AdamW([
        {"params": backbone_params, "lr": cfg.lr_backbone, "weight_decay": cfg.weight_decay},
        {"params": head_params, "lr": cfg.lr_head, "weight_decay": cfg.weight_decay},
    ], betas=(0.9, 0.999))


def set_optimizer_lr(optimizer, lr_backbone, lr_head):
    optimizer.param_groups[0]["lr"] = lr_backbone
    optimizer.param_groups[1]["lr"] = lr_head


def train_one_epoch(model, loader, optimizer, ce_loss_fn, dice_loss_fn, scaler, device, cfg, epoch):
    model.train()
    total_loss = total_ce = total_dice = total_count = 0.0
    use_amp = cfg.amp == "fp16" and device.type == "cuda"
    pbar = tqdm(loader, desc=f"Train {epoch}/{cfg.epochs}", leave=False)
    for img, mask, _ in pbar:
        img = img.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=use_amp):
            logits = model(img)
            if logits.shape[-2:] != mask.shape[-2:]:
                logits = F.interpolate(logits, size=mask.shape[-2:], mode="bilinear", align_corners=False)
            loss_ce = ce_loss_fn(logits, mask)
            loss_dice = dice_loss_fn(logits, mask)
            loss = cfg.ce_weight * loss_ce + cfg.dice_weight * loss_dice
        scaler.scale(loss).backward()
        if cfg.grad_clip and cfg.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        bs = img.size(0)
        total_loss += float(loss.detach().cpu()) * bs
        total_ce += float(loss_ce.detach().cpu()) * bs
        total_dice += float(loss_dice.detach().cpu()) * bs
        total_count += bs
        pbar.set_postfix({"loss": f"{float(loss.detach().cpu()):.4f}", "dice": f"{float(loss_dice.detach().cpu()):.4f}"})
    return {"loss": total_loss / max(total_count, 1), "ce": total_ce / max(total_count, 1), "dice_loss": total_dice / max(total_count, 1)}


@torch.no_grad()
def evaluate(model, loader, ce_loss_fn, dice_loss_fn, device, cfg, desc="Val"):
    model.eval()
    total_loss = total_ce = total_dice = total_count = 0.0
    conf = np.zeros((cfg.num_classes, cfg.num_classes), dtype=np.int64)
    use_amp = cfg.amp == "fp16" and device.type == "cuda"
    for img, mask, _ in tqdm(loader, desc=desc, leave=False):
        img = img.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with autocast(enabled=use_amp):
            logits = model(img)
            if logits.shape[-2:] != mask.shape[-2:]:
                logits = F.interpolate(logits, size=mask.shape[-2:], mode="bilinear", align_corners=False)
            loss_ce = ce_loss_fn(logits, mask)
            loss_dice = dice_loss_fn(logits, mask)
            loss = cfg.ce_weight * loss_ce + cfg.dice_weight * loss_dice
        pred = torch.argmax(logits, dim=1)
        bs = img.size(0)
        total_loss += float(loss.detach().cpu()) * bs
        total_ce += float(loss_ce.detach().cpu()) * bs
        total_dice += float(loss_dice.detach().cpu()) * bs
        total_count += bs
        pred_np = pred.detach().cpu().numpy()
        mask_np = mask.detach().cpu().numpy()
        for p, t in zip(pred_np, mask_np):
            update_confusion_matrix(conf, p, t, cfg.num_classes, cfg.ignore_index)
    metrics = compute_metrics_from_conf(conf)
    metrics.update({
        "loss": total_loss / max(total_count, 1),
        "ce": total_ce / max(total_count, 1),
        "dice_loss": total_dice / max(total_count, 1),
        "confusion_matrix": conf.tolist(),
    })
    return metrics


def save_checkpoint(path, epoch, model, optimizer, scaler, best_miou, best_panicle_iou, cfg, history):
    torch.save({
        "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "best_miou": best_miou, "best_panicle_iou": best_panicle_iou,
        "config": asdict(cfg), "history": history, "class_names": CLASS_NAMES,
    }, path)


def resolve_resume_path(cfg, ckpt_dir):
    resume = cfg.resume
    if resume is None or str(resume).strip() == "" or str(resume).strip().lower() == "auto":
        auto_path = os.path.join(ckpt_dir, "last.pth")
        if os.path.exists(auto_path):
            print(f"[Resume] 自动发现: {auto_path}")
            return auto_path
        print("[Resume] 无 last.pth，从头训练")
        return None
    if str(resume).strip().lower() in {"none", "no", "false", "0"}:
        return None
    if not os.path.exists(str(resume).strip()):
        raise FileNotFoundError(f"resume 路径不存在: {resume}")
    return str(resume).strip()


def load_resume(path, model, optimizer, scaler, device):
    print(f"[Resume] 加载: {path}")
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
        if optimizer and ckpt.get("optimizer"):
            optimizer.load_state_dict(ckpt["optimizer"])
        if scaler and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_miou = float(ckpt.get("best_miou", 0.0))
        best_panicle_iou = float(ckpt.get("best_panicle_iou", 0.0))
        history = ckpt.get("history", [])
    else:
        model.load_state_dict(ckpt, strict=True)
        start_epoch, best_miou, best_panicle_iou, history = 1, 0.0, 0.0, []
    print(f"[Resume] start_epoch={start_epoch}, best_miou={best_miou:.5f}")
    return start_epoch, best_miou, best_panicle_iou, history


def load_pretrained_weights(model, pretrained_path):
    if not os.path.exists(pretrained_path):
        raise FileNotFoundError(f"预训练权重不存在: {pretrained_path}")
    print(f"[Pretrain] 加载预训练权重: {pretrained_path}")
    state_dict = torch.load(pretrained_path, map_location="cpu")
    if isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]
    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[7:]
        cleaned[k] = v
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(f"[Pretrain] 加载完成: missing={len(missing)}, unexpected={len(unexpected)}")
    if missing:
        print(f"[Pretrain] missing keys (前5个): {missing[:5]}")


def load_backbone_weights(model: DINOv3SegmentationModel, ckpt_path: str, role: Optional[str] = None) -> None:
    """
    通用 backbone 权重加载器。
    支持：
      - 官方 DINOv3 原始 .pth
      - Stage-1 rice_dinov3s_teacher_backbone.pth / rice_dinov3s_student_backbone.pth
      - Stage-1 rice_dinov3s_full_ssl_state.pth（按 role 提取 teacher_backbone / student_backbone）
    只注入 model.backbone，adapter/head 保持随机初始化。
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"backbone 权重不存在: {ckpt_path}")
    print(f"[Backbone] 加载权重: {ckpt_path}" + (f" (role={role})" if role else ""))

    ckpt = torch.load(ckpt_path, map_location="cpu")

    if isinstance(ckpt, dict):
        extracted = False
        if role == "teacher":
            if "teacher_backbone" in ckpt and isinstance(ckpt["teacher_backbone"], dict):
                tb = ckpt["teacher_backbone"]
                if all(isinstance(v, torch.Tensor) for v in tb.values()):
                    ckpt = tb
                    print("[Backbone] 从 checkpoint 提取 teacher_backbone")
                    extracted = True
                elif "backbone" in tb and isinstance(tb["backbone"], dict):
                    ckpt = tb["backbone"]
                    print("[Backbone] 从 checkpoint 提取 teacher_backbone -> backbone")
                    extracted = True
            if not extracted and "backbone" in ckpt and isinstance(ckpt["backbone"], dict):
                ckpt = ckpt["backbone"]
                print("[Backbone] 从 checkpoint 提取 backbone (teacher fallback)")
                extracted = True
        elif role == "student":
            if "student_backbone" in ckpt and isinstance(ckpt["student_backbone"], dict):
                sb = ckpt["student_backbone"]
                if all(isinstance(v, torch.Tensor) for v in sb.values()):
                    ckpt = sb
                    print("[Backbone] 从 checkpoint 提取 student_backbone")
                    extracted = True
                elif "backbone" in sb and isinstance(sb["backbone"], dict):
                    ckpt = sb["backbone"]
                    print("[Backbone] 从 checkpoint 提取 student_backbone -> backbone")
                    extracted = True
            if not extracted and "backbone" in ckpt and isinstance(ckpt["backbone"], dict):
                ckpt = ckpt["backbone"]
                print("[Backbone] 从 checkpoint 提取 backbone (student fallback)")
                extracted = True
        else:
            for key in ["model", "state_dict", "backbone", "teacher_backbone", "teacher", "student"]:
                if key in ckpt and isinstance(ckpt[key], dict):
                    candidate = ckpt[key]
                    if all(isinstance(v, torch.Tensor) for v in candidate.values()):
                        ckpt = candidate
                        print(f"[Backbone] 从 checkpoint 提取 {key}")
                        extracted = True
                        break
                    elif "backbone" in candidate and isinstance(candidate["backbone"], dict):
                        ckpt = candidate["backbone"]
                        print(f"[Backbone] 从 checkpoint 提取 {key} -> backbone")
                        extracted = True
                        break
        if not extracted:
            if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
                print("[Backbone] checkpoint 即为原始 state_dict，直接加载")
            else:
                print("[Backbone][WARN] 未识别到标准嵌套键，尝试直接作为 state_dict 处理")

    state = {}
    for k, v in ckpt.items():
        if not isinstance(v, torch.Tensor):
            continue
        nk = k
        for prefix in ["module.", "backbone.", "teacher.", "student.", "model."]:
            if nk.startswith(prefix):
                nk = nk[len(prefix):]
        if nk.startswith("model.") and not nk.startswith("model.blocks"):
            maybe = nk[len("model."):]
            if maybe.startswith(("cls_token", "storage_tokens", "mask_token", "patch_embed", "blocks", "norm", "head")):
                nk = maybe
        state[nk] = v

    backbone_state = model.backbone.state_dict()
    loadable = {}
    skipped = []
    for k, v in state.items():
        if k in backbone_state and tuple(v.shape) == tuple(backbone_state[k].shape):
            loadable[k] = v
        elif k in backbone_state:
            skipped.append((k, tuple(v.shape), tuple(backbone_state[k].shape)))

    missing, unexpected = model.backbone.load_state_dict(loadable, strict=False)
    print(f"[Backbone] 成功加载: {len(loadable)} / {len(backbone_state)} 个张量")
    if missing:
        print(f"[Backbone] missing keys ({len(missing)}): {missing[:5]}...")
    if skipped[:5]:
        print(f"[Backbone] shape mismatch examples: {skipped[:5]}")
    if len(loadable) < 120:
        print("[Backbone][WARNING] 加载成功张量过少，可能 key 不匹配或权重文件错误")

def train(cfg: TrainConfig):
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensure_dir(cfg.output_dir)
    ckpt_dir = os.path.join(cfg.output_dir, "checkpoints")
    ensure_dir(ckpt_dir)
    save_json(asdict(cfg), os.path.join(cfg.output_dir, "config.json"))

    print("\n" + "=" * 80)
    print("RiceSEG Finetune: DINOv3-S/16 + Mask2Former-style")
    print("=" * 80)
    if cfg.official_backbone_pth:
        print(f"official_backbone_pth : {cfg.official_backbone_pth}")
    elif cfg.stage1_teacher_pth:
        print(f"stage1_teacher_pth    : {cfg.stage1_teacher_pth}")
    elif cfg.stage1_student_pth:
        print(f"stage1_student_pth    : {cfg.stage1_student_pth}")
    else:
        print(f"pretrained_pth        : {cfg.pretrained_pth}")
    print(f"train_image_dir: {cfg.train_image_dir}")
    print(f"train_mask_dir : {cfg.train_mask_dir}")
    print(f"test_image_dir : {cfg.test_image_dir}")
    print(f"test_mask_dir  : {cfg.test_mask_dir}")
    print(f"output_dir     : {cfg.output_dir}")
    print(f"epochs         : {cfg.epochs}")
    print(f"batch_size     : {cfg.batch_size}")
    print(f"lr_backbone    : {cfg.lr_backbone}")
    print(f"lr_head        : {cfg.lr_head}")
    print(f"eval_only      : {cfg.eval_only}")
    print("=" * 80 + "\n")

    all_pairs = build_pairs(cfg.train_image_dir, cfg.train_mask_dir)
    all_pairs = validate_and_filter_pairs(all_pairs, cfg, "all-pairs")
    train_pairs, val_pairs = split_pairs(all_pairs, cfg.val_ratio, cfg.seed)
    print(f"[Dataset] train: {len(train_pairs):,}; val: {len(val_pairs):,}")

    train_set = RiceSEGDataset(cfg.train_image_dir, cfg.train_mask_dir, cfg, train=True,
                               pairs=train_pairs, already_validated=True)
    val_set = RiceSEGDataset(cfg.train_image_dir, cfg.train_mask_dir, cfg, train=False,
                             pairs=val_pairs, already_validated=True)

    test_pairs = build_pairs(cfg.test_image_dir, cfg.test_mask_dir)
    test_pairs = validate_and_filter_pairs(test_pairs, cfg, "test")
    test_set = RiceSEGDataset(cfg.test_image_dir, cfg.test_mask_dir, cfg, train=False,
                              pairs=test_pairs, already_validated=True)

    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=True, drop_last=False,
                              persistent_workers=(cfg.num_workers > 0))
    val_loader = DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=True, drop_last=False,
                            persistent_workers=(cfg.num_workers > 0))
    test_loader = DataLoader(test_set, batch_size=cfg.batch_size, shuffle=False,
                             num_workers=cfg.num_workers, pin_memory=True, drop_last=False,
                             persistent_workers=(cfg.num_workers > 0))

    backbone = RawDINOv3Small16(image_size=cfg.image_size, patch_size=16, num_register_tokens=4)
    model = DINOv3SegmentationModel(backbone, num_classes=cfg.num_classes).to(device)

    if cfg.official_backbone_pth:
        load_backbone_weights(model, cfg.official_backbone_pth)
        print("[Model] Adapter + Head 保持随机初始化（未加载权重），将随训练更新")
    elif cfg.stage1_teacher_pth:
        load_backbone_weights(model, cfg.stage1_teacher_pth, role="teacher")
        print("[Model] Adapter + Head 保持随机初始化（未加载权重），将随训练更新")
    elif cfg.stage1_student_pth:
        load_backbone_weights(model, cfg.stage1_student_pth, role="student")
        print("[Model] Adapter + Head 保持随机初始化（未加载权重），将随训练更新")
    else:
        load_pretrained_weights(model, cfg.pretrained_pth)

    print(f"[Model] total params: {count_params(model)/1e6:.2f}M")

    if cfg.eval_only:
        print("\n" + "=" * 80)
        print("[EvalOnly] 直接评估 Test 集（不训练）")
        print("=" * 80)
        ce_loss_fn = nn.CrossEntropyLoss(ignore_index=cfg.ignore_index)
        dice_loss_fn = MultiClassDiceLoss(num_classes=cfg.num_classes, ignore_index=cfg.ignore_index).to(device)
        test_result = evaluate(model, test_loader, ce_loss_fn, dice_loss_fn, device, cfg,
                               desc="Test-EvalOnly")
        print(f"\n[Test] {format_metrics(test_result)}")
        eval_path = os.path.join(cfg.output_dir, "eval_only_result.json")
        save_json(test_result, eval_path)
        print(f"[EvalOnly] 结果已保存: {eval_path}")
        return

    if cfg.use_class_weights:
        class_weights = compute_class_weights(cfg.train_mask_dir, cfg.num_classes, cfg.ignore_index,
                                              cfg.class_weight_max, pairs=train_pairs).to(device)
    else:
        class_weights = None
    ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights, ignore_index=cfg.ignore_index)
    dice_loss_fn = MultiClassDiceLoss(num_classes=cfg.num_classes, ignore_index=cfg.ignore_index).to(device)

    optimizer = build_optimizer(model, cfg)
    scaler = GradScaler(enabled=(cfg.amp == "fp16" and device.type == "cuda"))

    start_epoch, best_miou, best_panicle_iou, history = 1, 0.0, 0.0, []

    resume_path = resolve_resume_path(cfg, ckpt_dir)
    if resume_path is not None:
        start_epoch, best_miou, best_panicle_iou, history = load_resume(resume_path, model, optimizer, scaler, device)
        if start_epoch > cfg.epochs and getattr(cfg, "continue_epochs", 0) > 0:
            old = cfg.epochs
            cfg.epochs = start_epoch + int(cfg.continue_epochs) - 1
            print(f"[Resume] 延长训练至 epoch={cfg.epochs}")

    if start_epoch > cfg.epochs:
        print(f"[Resume] start_epoch={start_epoch} > epochs={cfg.epochs}，无需训练")
        return

    history_path = os.path.join(cfg.output_dir, "history.jsonl")

    print("\n[Train] 开始训练，每轮评估 val + test")
    sep = "-" * 170
    print(sep)
    header = (f"{'Epoch':>5} | {'TrainLoss':>10} | {'ValLoss':>9} | {'Val_mIoU':>8} | {'Val_FgIoU':>8} | "
              f"{'TestLoss':>9} | {'Test_mIoU':>8} | {'Test_FgIoU':>8} | {'LR_b':>9} | {'LR_h':>9} | {'Best':>6}")
    print(header)
    print(sep)

    best_test_miou = 0.0
    best_test_panicle_iou = 0.0

    for epoch in range(start_epoch, cfg.epochs + 1):
        if epoch <= cfg.freeze_backbone_epochs:
            set_requires_grad(model.backbone, False)
            model.backbone.eval()
        else:
            set_requires_grad(model.backbone, True)

        min_lr_b = cfg.lr_backbone * cfg.min_lr_ratio
        min_lr_h = cfg.lr_head * cfg.min_lr_ratio
        lr_b = cosine_lr(cfg.lr_backbone, min_lr_b, epoch, cfg.epochs, cfg.warmup_epochs)
        lr_h = cosine_lr(cfg.lr_head, min_lr_h, epoch, cfg.epochs, cfg.warmup_epochs)
        if epoch <= cfg.freeze_backbone_epochs:
            lr_b = 0.0
        set_optimizer_lr(optimizer, lr_b, lr_h)

        train_result = train_one_epoch(model, train_loader, optimizer, ce_loss_fn, dice_loss_fn,
                                       scaler, device, cfg, epoch)
        val_result = evaluate(model, val_loader, ce_loss_fn, dice_loss_fn, device, cfg, desc=f"Val {epoch}")
        test_result = evaluate(model, test_loader, ce_loss_fn, dice_loss_fn, device, cfg, desc=f"Test {epoch}")

        is_best = False
        if float(val_result["miou"]) > best_miou:
            best_miou = float(val_result["miou"])
            is_best = True
            if not cfg.save_only_best:
                save_checkpoint(os.path.join(ckpt_dir, "best_miou.pth"), epoch, model, optimizer, scaler,
                                best_miou, best_panicle_iou, cfg, history)
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "best_miou_model_only.pth"))

        if float(val_result["panicle_iou"]) > best_panicle_iou:
            best_panicle_iou = float(val_result["panicle_iou"])
            if not cfg.save_only_best:
                save_checkpoint(os.path.join(ckpt_dir, "best_panicle_iou.pth"), epoch, model, optimizer, scaler,
                                best_miou, best_panicle_iou, cfg, history)
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "best_panicle_iou_model_only.pth"))

        if float(test_result["miou"]) > best_test_miou:
            best_test_miou = float(test_result["miou"])
        if float(test_result["panicle_iou"]) > best_test_panicle_iou:
            best_test_panicle_iou = float(test_result["panicle_iou"])

        record = {
            "epoch": epoch,
            "train": train_result,
            "val": val_result,
            "test": test_result,
            "lr_backbone": lr_b,
            "lr_head": lr_h,
            "best_miou": best_miou,
            "best_panicle_iou": best_panicle_iou,
            "best_test_miou": best_test_miou,
            "best_test_panicle_iou": best_test_panicle_iou,
            "is_best_miou": is_best,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        history.append(record)
        append_jsonl(record, history_path)
        if not cfg.save_only_best:
            save_json(history, os.path.join(cfg.output_dir, "history.json"))

        if not cfg.save_only_best:
            save_checkpoint(os.path.join(ckpt_dir, "last.pth"), epoch, model, optimizer, scaler,
                            best_miou, best_panicle_iou, cfg, history)
            if epoch % cfg.save_every == 0 or epoch == cfg.epochs:
                save_checkpoint(os.path.join(ckpt_dir, f"epoch_{epoch:04d}.pth"), epoch, model, optimizer, scaler,
                                best_miou, best_panicle_iou, cfg, history)

        print(f"{epoch:5d} | {train_result['loss']:10.5f} | {val_result['loss']:9.5f} | "
              f"{val_result['miou']:8.5f} | {val_result['panicle_iou']:8.5f} | "
              f"{test_result['loss']:9.5f} | {test_result['miou']:8.5f} | {test_result['panicle_iou']:8.5f} | "
              f"{lr_b:9.2e} | {lr_h:9.2e} | {'*' if is_best else '' :>6}")

        per_class_path = os.path.join(cfg.output_dir, "per_class_last.txt")
        with open(per_class_path, "w", encoding="utf-8") as f:
            f.write(f"Epoch {epoch}\n\n")
            f.write(f"[Val]  {format_metrics(val_result)}\n")
            for i, name in enumerate(CLASS_NAMES):
                f.write(f"  {i} {name}: IoU={val_result['class_iou'][i]:.6f}, Dice={val_result['class_dice'][i]:.6f}\n")
            f.write(f"\n[Test] {format_metrics(test_result)}\n")
            for i, name in enumerate(CLASS_NAMES):
                f.write(f"  {i} {name}: IoU={test_result['class_iou'][i]:.6f}, Dice={test_result['class_dice'][i]:.6f}\n")

    print("\n[Done] 训练完成")
    # save_only_best 模式：训练所有 epoch 结束才写一次完整 history.json（省 IO/存储）
    if cfg.save_only_best:
        save_json(history, os.path.join(cfg.output_dir, "history.json"))
    print(f"Best Val mIoU: {best_miou:.6f}")
    print(f"Best Val Fg IoU: {best_panicle_iou:.6f}")
    print(f"Best Test mIoU: {best_test_miou:.6f}")
    print(f"Best Test Fg IoU: {best_test_panicle_iou:.6f}")
    print(f"输出目录: {cfg.output_dir}")

# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser("RiceSEG Finetune from pretrained panicle model (4-source support)")

    parser.add_argument("--pretrained_pth", type=str, default=TrainConfig.pretrained_pth,
                        help="Stage2 训练好的完整分割模型权重路径")
    parser.add_argument("--official_backbone_pth", type=str, default=None,
                        help="官方预训练 DINOv3 backbone 权重路径，如 dinov3_vits16_pretrain_lvd1689m-08c60483.pth")
    parser.add_argument("--stage1_teacher_pth", type=str, default=None,
                        help="Stage-1 SSL 训练出的 teacher backbone 权重路径，如 rice_dinov3s_teacher_backbone.pth")
    parser.add_argument("--stage1_student_pth", type=str, default=None,
                        help="Stage-1 SSL 训练出的 student backbone 权重路径，如 rice_dinov3s_student_backbone.pth")
    parser.add_argument("--eval_only", action="store_true",
                        help="仅评估 Test 集，不进入训练循环（独立开关，与权重来源无关）")

    parser.add_argument("--train_image_dir", type=str, default=TrainConfig.train_image_dir)
    parser.add_argument("--train_mask_dir", type=str, default=TrainConfig.train_mask_dir)
    parser.add_argument("--test_image_dir", type=str, default=TrainConfig.test_image_dir)
    parser.add_argument("--test_mask_dir", type=str, default=TrainConfig.test_mask_dir)
    parser.add_argument("--output_dir", type=str, default=TrainConfig.output_dir)

    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch_size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--num_workers", type=int, default=TrainConfig.num_workers)
    parser.add_argument("--save_only_best", action=argparse.BooleanOptionalAction,
                        default=TrainConfig.save_only_best,
                        help="Only keep best_miou/best_panicle_iou *_model_only.pth; skip per-epoch/last/best-full checkpoints (default: %(default)s)")

    parser.add_argument("--lr_backbone", type=float, default=TrainConfig.lr_backbone)
    parser.add_argument("--lr_head", type=float, default=TrainConfig.lr_head)
    parser.add_argument("--freeze_backbone_epochs", type=int, default=TrainConfig.freeze_backbone_epochs)
    parser.add_argument("--warmup_epochs", type=int, default=TrainConfig.warmup_epochs)

    parser.add_argument("--amp", type=str, default=TrainConfig.amp, choices=["fp16", "none"])
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)

    parser.add_argument("--dice_weight", type=float, default=TrainConfig.dice_weight)
    parser.add_argument("--no_class_weights", action="store_true")
    parser.add_argument("--val_ratio", type=float, default=TrainConfig.val_ratio)

    parser.add_argument("--save_every", type=int, default=TrainConfig.save_every)
    parser.add_argument("--resume", type=str, default=TrainConfig.resume)
    parser.add_argument("--no_skip_bad_files", action="store_true")

    args = parser.parse_args()
    cfg = TrainConfig(**{k: v for k, v in vars(args).items() if k not in [
        "no_class_weights", "no_skip_bad_files", "eval_only",
        "official_backbone_pth", "stage1_teacher_pth", "stage1_student_pth"
    ]})
    cfg.use_class_weights = not args.no_class_weights
    cfg.skip_bad_files = not args.no_skip_bad_files
    cfg.eval_only = args.eval_only
    cfg.official_backbone_pth = args.official_backbone_pth
    cfg.stage1_teacher_pth = args.stage1_teacher_pth
    cfg.stage1_student_pth = args.stage1_student_pth
    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)
