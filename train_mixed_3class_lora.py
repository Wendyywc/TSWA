#!/usr/bin/env python
# coding=utf-8
"""Three-stage LoRA training for Qwen2.5-VL on ECTR.

Place train.json, val.json, test.json and testset/ next to this script or
pass their locations explicitly. The default schedule uses 3, 6 and 6 epochs.
The weighted stage uses weights 1, 3 and 10 for description, reasoning and
judgment. See STAGE_EPOCHS and STAGE_LEARNING_RATES below.
"""

# ==================== 默认配置区域 ====================
import os
_BUNDLE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = {
    "base_dir": _BUNDLE,
    "model_path": os.path.join(_BUNDLE, "Qwen2.5-VL-7B-Instruct"),
    "output_dir": os.path.join(_BUNDLE, "runs"),
    # Input JSON files use paths relative to base_dir.
    "train_files": [os.path.join(_BUNDLE, "train.json")],
    "validation_files": [os.path.join(_BUNDLE, "val.json")],
    "test_files": [os.path.join(_BUNDLE, "test.json")],
    # 兼容旧配置（如果使用分开的数据文件）
    "img1_img2_files": [],  # 已废弃，使用train_files代替
    "equal_files": [],  # 已废弃，使用train_files代替
    "training_stage": "auto",  # auto（自动连续训练）, spatial-details, full-cot, weighted-cot
    "epochs": 6,
    "batch_size": 1,
    "learning_rate": 5e-5,
    "max_samples": 0,
    "max_steps": 0,
    "gradient_accumulation_steps": 16,
    "warmup_ratio": 0.05,
    "save_steps": 200,
    "eval_steps": 50,
    "save_epochs": [5, 10, 15],  # 更新为适配新的epoch数量
    "logging_steps": 2,
    "max_grad_norm": 0.3,
    "weight_decay": 0.01,
    # 数据平衡参数
    "balance_classes": True,  # 是否平衡三类数据
    "max_samples_per_class": 5000,  # 小数据场景下尽量保留全部样本
}

# LoRA配置参数
LORA_CONFIG = {
    "r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
    "target_modules": [
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
}

# 不同阶段的学习率配置
STAGE_LEARNING_RATES = {
    "spatial-details": 5e-5,
    "full-cot": 3e-5,         # 阶段2学习率（完整CoT训练）
    "weighted-cot": 1.5e-5,    # 阶段3学习率（加权CoT训练）
    # 兼容旧命名
    "reason-closer": 3e-5,
    "closer": 1.5e-5,
}

# 不同阶段的epoch配置
STAGE_EPOCHS = {
    "spatial-details": 3,   # 原 5 -> 3 (约 1500 步，足够对齐视觉了)
    "full-cot": 6,          # 原 12 -> 6 (约 3000 步，学推理逻辑)
    "weighted-cot": 6,      # 原 12 -> 6 (约 3000 步，结果强化)
    # 兼容旧命名
    "reason-closer": 6,
    "closer": 6,
}

# ===================================================

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
import argparse
import random
from typing import List, Dict, Any
from collections import Counter
import torch
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
import re
try:
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
    if hasattr(torch, "set_num_interop_threads"):
        torch.set_num_interop_threads(1)
except Exception:
    pass

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# 🔥【核心修复】使用官方推荐的 qwen_vl_utils 处理视觉信息
try:
    from qwen_vl_utils import process_vision_info
    QWEN_VL_UTILS_AVAILABLE = True
    print("="*60)
    print("✅ qwen-vl-utils 已安装并启用")
    print("   将使用官方推荐的 process_vision_info 处理视觉信息")
    print("="*60)
except ImportError:
    QWEN_VL_UTILS_AVAILABLE = False
    print("="*60)
    print("⚠️ 警告: qwen-vl-utils 未安装")
    print("   将使用备用方法（手动加载图像）")
    print("   建议运行: pip install qwen-vl-utils")
    print("="*60)

try:
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    ACCELERATE_AVAILABLE = True
except ImportError:
    ACCELERATE_AVAILABLE = False
    print("Warning: accelerate not available, falling back to basic training")


def is_bf16_supported() -> bool:
    """Check whether current hardware+PyTorch build supports bf16 training."""
    if not torch.cuda.is_available():
        return False
    try:
        if hasattr(torch.cuda, "is_bf16_supported"):
            return torch.cuda.is_bf16_supported()
        device_index = torch.cuda.current_device() if torch.cuda.device_count() > 0 else 0
        capability = torch.cuda.get_device_capability(device_index)
        major = capability[0] if isinstance(capability, tuple) else capability
        return major >= 8  # Ampere及以上通常支持bf16
    except Exception:
        return False


def resolve_path(p: str, base_dir: str) -> str:
    """Normalize a possibly Windows-style relative path"""
    if not p:
        return p

    p_norm = p.replace("\\", os.sep)
    if os.path.isabs(p_norm):
        cand = p_norm
    else:
        cand = os.path.join(base_dir, p_norm)

    if os.path.exists(cand):
        return cand

    # 修复task_name最后的_变成.的逻辑
    parts = cand.split(os.sep)
    for i in range(len(parts)):
        if parts[i].endswith('_'):
            alt_parts = parts.copy()
            alt_parts[i] = alt_parts[i][:-1] + '.'
            alt = os.sep.join(alt_parts)
            if os.path.exists(alt):
                return alt

    return cand


class Mixed3ClassDataset(Dataset):
    """支持三类数据（img1/img2/equal）混合训练的数据集"""

    def __init__(self, processor, train_files: List[str] = None, img1_img2_files: List[str] = None,
                 equal_files: List[str] = None, base_dir: str = None, max_samples: int = None,
                 training_stage="spatial-details", balance_classes: bool = True,
                 max_samples_per_class: int = 1000,
                 target_counts: Dict[str, int] | None = None,
                 upsample_if_needed: bool = True):
        """
        初始化数据集

        Args:
            processor: 处理器
            train_files: 混合数据文件列表（优先使用，包含三类数据）
            img1_img2_files: img1/img2数据文件列表（兼容旧配置）
            equal_files: equal数据文件列表（兼容旧配置）
            base_dir: 基础目录
            max_samples: 最大样本数
            training_stage: 训练阶段
            balance_classes: 是否平衡类别
            max_samples_per_class: 每类最大样本数
        """
        self.processor = processor
        self.training_stage = training_stage
        self.current_epoch = 0  # 支持动态切换阶段
        self.failed_image_loads = 0
        self.balance_classes = balance_classes
        self.max_samples_per_class = max_samples_per_class
        self.target_counts = target_counts or {}
        self.upsample_if_needed = upsample_if_needed

        if max_samples is not None and max_samples <= 0:
            max_samples = None

        # 分别加载img1/img2数据和equal数据
        img1_samples = []
        img2_samples = []
        equal_samples = []

        # 优先使用train_files（混合数据文件）
        files_to_load = []
        if train_files and len(train_files) > 0:
            files_to_load = train_files
            print(f"📂 使用混合数据文件: {train_files}")
        else:
            # 兼容旧配置：使用分开的文件
            if img1_img2_files:
                files_to_load.extend(img1_img2_files)
            if equal_files:
                files_to_load.extend(equal_files)
            print(f"📂 使用分开的数据文件: img1_img2={img1_img2_files}, equal={equal_files}")

        # 从所有文件中加载数据并自动分类
        for jf in files_to_load:
            jf_abs = jf if os.path.isabs(jf) else os.path.abspath(jf)
            if not os.path.exists(jf_abs):
                print(f"⚠️  文件不存在: {jf_abs}")
                continue

            with open(jf_abs, 'r', encoding='utf-8') as f:
                data = json.load(f)
            items = data if isinstance(data, list) else [data]

            for item in items:
                messages = item.get('messages', [])
                # Normalize image paths
                for m in messages:
                    if 'content' in m and isinstance(m['content'], list):
                        for c in m['content']:
                            if isinstance(c, dict) and c.get('type') == 'image' and 'image' in c:
                                c['image'] = resolve_path(c['image'], base_dir)

                target_dict = item.get('target')
                if not target_dict or 'closer to completion' not in target_dict:
                    print(f"⚠️ 数据警告: 样本缺少 'closer to completion' 标签，已跳过 (id={item.get('id', 'unknown')})")
                    continue

                closer_raw = target_dict.get('closer to completion')
                if closer_raw is None:
                    print(f"⚠️ 数据警告: 样本标签为空，已跳过 (id={item.get('id', 'unknown')})")
                    continue

                closer = closer_raw.lower()
                if closer == 'img1':
                    img1_samples.append(item)
                elif closer == 'img2':
                    img2_samples.append(item)
                elif closer == 'equal':
                    equal_samples.append(item)

        print(f"📊 原始数据统计:")
        print(f"  img1: {len(img1_samples)}")
        print(f"  img2: {len(img2_samples)}")
        print(f"  equal: {len(equal_samples)}")

        # 如果提供了 target_counts，则按需求采样/上采样
        if self.target_counts:
            def apply_target(samples_list, target_num, name):
                if target_num <= 0:
                    return []
                if len(samples_list) >= target_num:
                    return random.sample(samples_list, target_num)
                if self.upsample_if_needed and len(samples_list) > 0:
                    need = target_num - len(samples_list)
                    # 上采样补足
                    extras = random.choices(samples_list, k=need)
                    print(f"🔁 上采样 {name}: {len(samples_list)} -> {target_num} (补 {need})")
                    return samples_list + extras
                print(f"⚠️ {name} 数据不足：{len(samples_list)}/{target_num}，不进行上采样")
                return samples_list

            img1_target = int(self.target_counts.get('img1', 0))
            img2_target = int(self.target_counts.get('img2', 0))
            equal_target = int(self.target_counts.get('equal', 0))

            if img1_target or img2_target or equal_target:
                img1_samples = apply_target(img1_samples, img1_target, "img1")
                img2_samples = apply_target(img2_samples, img2_target, "img2")
                equal_samples = apply_target(equal_samples, equal_target, "equal")
                print(f"🎯 按自定义 target_counts 采样完成: img1={len(img1_samples)}, img2={len(img2_samples)}, equal={len(equal_samples)}")
        # 否则使用内置的平衡策略
        elif self.balance_classes:
            base_count = min(len(img1_samples), len(img2_samples))
            if base_count == 0:
                raise ValueError("img1/img2 数据不足，无法构建数据集")

            target_base_count = base_count
            if self.max_samples_per_class > 0:
                target_base_count = min(target_base_count, self.max_samples_per_class)

            # 在阶段3（closer）提高 equal 占比到与 img1/img2 持平，强化equal识别
            # [Fix] 始终保持 1:1:1 的比例，除非有特殊需求
            if self.training_stage == "closer":
                min_count = min(len(img1_samples), len(img2_samples), len(equal_samples))
                target_base_count = min_count
                target_equal_count = min_count
                print(f"   - 阶段3均衡策略：三类下采样至最小类数量 {min_count}（1:1:1）")
            else:
                # [Fix] 早期阶段也保持 Equal 数据量与 Img1/Img2 一致，不进行削减
                target_equal_count = target_base_count
                # target_equal_count = max(1, int(target_base_count * 0.5))

            print("⚖️ 动态平衡策略生效：")
            print(f"   - Img1/Img2 目标数量: {target_base_count} (占原数量 {target_base_count/base_count:.2%})")
            print(f"   - Equal 目标数量: {target_equal_count} (保持 1:1:1 比例)")

            if len(img1_samples) > target_base_count:
                img1_samples = random.sample(img1_samples, target_base_count)

            if len(img2_samples) > target_base_count:
                img2_samples = random.sample(img2_samples, target_base_count)

            if len(equal_samples) > target_equal_count:
                print(f"🔪 策略性削减 equal 数据: {len(equal_samples)} -> {target_equal_count}")
                equal_samples = random.sample(equal_samples, target_equal_count)
        else:
            # balance_classes=False，不使用任何数据均衡，保持原始数据
            print("✅ 数据均衡已禁用，使用所有原始数据（不进行任何采样或均衡）")

        # 合并所有样本并打乱
        self.samples = img1_samples + img2_samples + equal_samples
        random.shuffle(self.samples)

        # 统计最终数据分布
        final_labels = []
        for item in self.samples:
            closer = item.get('target', {}).get('closer to completion', '').lower()
            final_labels.append(closer)

        label_counts = Counter(final_labels)
        print(f"\n📊 最终数据集统计:")
        print(f"  总样本数: {len(self.samples)}")
        print(f"  数据分布:")
        for label, count in sorted(label_counts.items()):
            print(f"    {label}: {count} ({count/len(self.samples)*100:.2f}%)")
        print(f"  训练阶段: {self.training_stage}")

        # 预加载图片到内存，加速后续读取（数据量几千张以内可接受）
        self.image_cache = {}
        if len(self.samples) > 0:
            print("🚀 正在预加载图片到内存，加速训练数据读取...")
            preload_errors = 0
            for sample in self.samples:
                for m in sample.get('messages', []):
                    for c in m.get('content', []):
                        if isinstance(c, dict) and c.get('type') == 'image':
                            img_path = c.get('image')
                            if not img_path or img_path in self.image_cache:
                                continue
                            try:
                                img = Image.open(img_path).convert('RGB')
                                self.image_cache[img_path] = img
                            except Exception:
                                preload_errors += 1
            if preload_errors > 0:
                print(f"⚠️  预加载有 {preload_errors} 张图片失败，训练时将按需读取并回退填充。")

        # 打印前5个样本的target预览
        print(f"\n🔍 前5个样本的target预览:")
        for i in range(min(5, len(self.samples))):
            target_dict = self.samples[i]['target']
            closer = target_dict.get('closer to completion', '')
            print(f"  样本 {i}: closer to completion = {closer}")

    def set_epoch(self, epoch: int):
        """由回调调用，动态切换训练阶段（单循环课程学习）"""
        self.current_epoch = epoch
        s1 = STAGE_EPOCHS.get("spatial-details", 0)
        s2 = STAGE_EPOCHS.get("full-cot", 0)
        s3 = STAGE_EPOCHS.get("weighted-cot", 0)
        if epoch < s1:
            self.training_stage = "spatial-details"
        elif epoch < s1 + s2:
            self.training_stage = "full-cot"
        else:
            self.training_stage = "weighted-cot"
        print(f"🔄 [Dataset] 切换到 Epoch {epoch}, 阶段模式: {self.training_stage}")

    def _sanitize_field(self, text: str) -> str:
        """
        训练前清洗字段，移除误混入的markdown标记与多余的closer行，避免模型学习到错误格式。
        """
        if not text:
            return ""
        t = str(text)
        # 移除以（可选的###）开头的 closer 行
        t = re.sub(r'(^|\n)\s*#{0,3}\s*closer\s*to\s*completion\s*[:：].*(?=\n|$)', '', t, flags=re.IGNORECASE)
        # 移除误放入的 markdown 小节标题（reason / spatial details）
        t = re.sub(r'(^|\n)\s*#{0,3}\s*reason\s*[:：]\s*', r'\n', t, flags=re.IGNORECASE)
        t = re.sub(r'(^|\n)\s*#{0,3}\s*spatial\s*details\s*[:：]\s*', r'\n', t, flags=re.IGNORECASE)
        # 压缩多余空行
        t = re.sub(r'\n{3,}', '\n\n', t).strip()
        return t

    def get_image_load_stats(self):
        return self.failed_image_loads

    def _build_target_text(self, spatial_details, closer, reason="", sample_idx=None):
        """
        根据训练阶段构建不同的target文本 - 使用JSON文件中的输出格式

        【三阶段课程学习策略】
        - 阶段1 (spatial-details): 只看图，只描述
        - 阶段2 (full-cot): 完整CoT输出（spatial details + reason + closer），推理段权重为 2
        - 阶段3 (weighted-cot): 完整CoT输出（spatial details + reason + closer），三段权重为 1、3、10

        Args:
            spatial_details: 空间细节
            closer: 完成度标签
            reason: 原因分析
            sample_idx: 样本索引，用于确定性随机
        """
        # 基础 Full CoT 格式
        full_text = f"spatial details: {spatial_details}\nreason: {reason}\ncloser to completion: {closer}"

        if self.training_stage == "spatial-details":
            # 【阶段 1】保持完整格式，但后续通过label mask只监督spatial部分
            return full_text

        elif self.training_stage == "full-cot" or self.training_stage == "reason-closer":
            # 【阶段 2】完整CoT训练：spatial details + reason + closer to completion
            # 保留 spatial details 作为上下文，让模型建立完整的推理链
            return full_text

        elif self.training_stage == "weighted-cot" or self.training_stage == "closer":
            # 【阶段 3】完整CoT训练：spatial details + reason + closer to completion
            # 绝对不要在这里把 spatial/reason 删掉，否则模型会"失忆"
            # 通过 WeightedFocusTrainer 的 focus_weight 来强化结论部分的 Loss
            return full_text

        # 默认格式（如果没有匹配到任何阶段）
        return full_text

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        messages = sample['messages']

        target_dict = sample.get('target', {})
        spatial_details = target_dict.get('spatial details', 'No details provided.')
        reason = target_dict.get('reason', '')

        # 训练前清洗，防止数据中混入的“### closer/### reason”等污染监督信号
        spatial_details = self._sanitize_field(spatial_details)
        reason = self._sanitize_field(reason)

        # =========== 标签处理：保持与JSON文件一致的格式 ============
        raw_closer = target_dict.get('closer to completion', '').lower()

        # 保持原始格式：img1/img2/equal，不进行映射
        # 因为JSON文件要求的输出格式就是img1/img2/equal
        if raw_closer in ['img1', 'img2', 'equal']:
            closer = raw_closer
        else:
            # 兼容处理：如果已经是image 1/image 2格式，转换为img1/img2
            if raw_closer == 'image 1' or raw_closer == 'image1':
                closer = 'img1'
            elif raw_closer == 'image 2' or raw_closer == 'image2':
                closer = 'img2'
            else:
                closer = 'equal'  # 默认值
        # =========== 修改结束 ==========================================

        # 根据训练阶段构建target文本（使用映射后的closer）
        target = self._build_target_text(spatial_details, closer, reason, sample_idx=idx)

        # 计算reason结束位置（在target文本中）
        # 用于后续在token序列中准确定位reason结束位置
        reason_end_in_target_text = -1
        if (self.training_stage in ["full-cot", "weighted-cot", "reason-closer", "closer"]) and reason:
            # 阶段2和阶段3：target格式都是 "spatial details: ...\nreason: ...\ncloser to completion: ..."
            # 需要找到 reason 结束的位置（即 "closer to completion:" 之前）
            closer_text_pos = target.find("\ncloser to completion:")
            if closer_text_pos < 0:
                closer_text_pos = target.find("closer to completion:")
            if closer_text_pos >= 0:
                reason_end_in_target_text = closer_text_pos

        # 读取图片 - 使用 qwen_vl_utils 处理视觉信息（如果可用）
        if QWEN_VL_UTILS_AVAILABLE:
            # 使用官方推荐的方法处理视觉信息
            try:
                image_inputs, video_inputs = process_vision_info(messages)
                if idx == 0:
                    print(f"\n🔍 [qwen-vl-utils] 使用 process_vision_info 处理视觉信息")
                    print(f"   ✅ 成功处理 {len(image_inputs)} 张图片")
                elif idx < 3:
                    print(f"  ✅ [qwen-vl-utils] 处理视觉信息: {len(image_inputs)} 张图片")
            except Exception as e:
                # 如果 process_vision_info 失败，回退到手动加载
                if idx == 0:
                    print(f"\n⚠️ [qwen-vl-utils] process_vision_info 失败，回退到备用方法")
                    print(f"   错误: {e}")
                elif idx < 3:
                    print(f"  ⚠️ [qwen-vl-utils] 失败，使用备用方法: {e}")
                image_inputs = []
                video_inputs = None
                for m in messages:
                    for c in m.get('content', []):
                        if isinstance(c, dict) and c.get('type') == 'image':
                            path = c['image']
                            try:
                                if path in self.image_cache:
                                    img = self.image_cache[path].copy()
                                else:
                                    img = Image.open(path).convert('RGB')
                                image_inputs.append(img)
                                if idx < 3:
                                    print(f"  ✅ 图像加载成功: {os.path.basename(path)} - 尺寸: {img.size}")
                            except Exception as e2:
                                self.failed_image_loads += 1
                                if idx < 3:
                                    print(f"  ❌ 图像加载失败: {path} - {e2}")
                                raise RuntimeError(f"Cannot read input image: {path}")
        else:
            # 备用方法：手动加载图像（qwen-vl-utils 未安装）
            if idx == 0:
                print(f"\n🔍 [备用方法] 手动加载图像（qwen-vl-utils 未安装）")
            image_inputs = []
            video_inputs = None
            for m in messages:
                for c in m.get('content', []):
                    if isinstance(c, dict) and c.get('type') == 'image':
                        path = c['image']
                        try:
                            if path in self.image_cache:
                                img = self.image_cache[path].copy()
                            else:
                                img = Image.open(path).convert('RGB')
                            image_inputs.append(img)
                            if idx < 3:
                                print(f"  ✅ 图像加载成功: {os.path.basename(path)} - 尺寸: {img.size}")
                        except Exception as e:
                            self.failed_image_loads += 1
                            if idx < 3:
                                print(f"  ❌ 图像加载失败: {path} - {e}")
                            raise RuntimeError(f"Cannot read input image: {path}")

        # 【改进的标签掩码策略】只训练assistant响应部分
        # 步骤1: 构建完整文本（chat template已经包含assistant标记）

        # [修复] 插入系统提示词，确保训练与推理一致，强制英文输出
        # 复制消息列表以避免修改原始数据
        training_messages = []
        # 添加系统提示词
        training_messages.append({
            'role': 'system',
            'content': 'You are a helpful assistant. Please answer in English.'
        })
        # 添加原始消息
        training_messages.extend(messages)

        chat_prompt = self.processor.apply_chat_template(training_messages, tokenize=False, add_generation_prompt=True)
        # chat_prompt已经以<|im_start|>assistant\n结尾，直接添加target
        full_text = chat_prompt + target

        # 步骤2: 先tokenize只有user部分的文本（用于估算user部分长度）
        # 注意：chat_prompt已经包含assistant标记，我们需要找到assistant标记的位置
        user_only_inputs = self.processor.tokenizer(
            chat_prompt,
            return_tensors='pt',
            padding=False,
            truncation=False,
            add_special_tokens=True
        )
        L_user = user_only_inputs.input_ids.shape[1]  # user prompt的token长度（包含assistant标记）

        if idx < 3:
            print(f"\n🔍 === 调试信息 (Sample {idx}) ===")
            print(f"📝 Target: {target[:200]}...")
            print(f"📄 Full text长度: {len(full_text)}")
            print(f"📏 User部分token长度: {L_user}")

        # 步骤3: 处理完整输入（包含图像和完整文本）
        inputs = self.processor(
            text=full_text,
            images=image_inputs,
            return_tensors='pt',
            padding=False,
            truncation=False,
            max_length=4096  # [修复] 设置为4096，足够容纳2张图片+完整CoT（实际最大约2242 tokens）
        )

        input_ids = inputs.input_ids.squeeze(0)
        attention_mask = inputs.attention_mask.squeeze(0)

        # 提取视觉张量
        pixel_values = inputs.pixel_values.squeeze(0) if 'pixel_values' in inputs else None
        image_grid_thw = inputs.image_grid_thw.squeeze(0) if 'image_grid_thw' in inputs else None

        # 修复图像归一化范围
        if pixel_values is not None:
            pixel_values = torch.clamp(pixel_values, min=-1.0, max=1.0)

        # 修复image_grid_thw维度
        if image_grid_thw is not None:
            if image_grid_thw.dim() == 1:
                image_grid_thw = image_grid_thw.unsqueeze(0)

            if image_grid_thw.shape[-1] == 2:
                num_patches = image_grid_thw.shape[0]
                time_dim = torch.ones(
                    (num_patches, 1),
                    dtype=image_grid_thw.dtype,
                    device=image_grid_thw.device
                )
                image_grid_thw = torch.cat([time_dim, image_grid_thw], dim=1)

        # 步骤4: 构建标签掩码 - 只训练assistant响应部分
        try:
            target_start_pos = -1
            labels = input_ids.clone()

            # 查找<|im_start|>assistant标记（Qwen2.5-VL使用的格式）
            # assistant标记: [151644, 77091] = <|im_start|>assistant
            assistant_tokens = [151644, 77091]  # <|im_start|>assistant

            # 在input_ids中查找assistant标记
            input_ids_list = input_ids.tolist()
            assistant_start = -1
            for i in range(len(input_ids_list) - len(assistant_tokens) + 1):
                if input_ids_list[i:i+len(assistant_tokens)] == assistant_tokens:
                    assistant_start = i
                    target_start_pos = assistant_start + len(assistant_tokens)
                    break

            if assistant_start >= 0:
                # 找到assistant标记，只训练assistant响应部分（从assistant标记之后开始）
                labels[:assistant_start + len(assistant_tokens)] = -100
                valid_count = (labels != -100).sum().item()
                if idx < 3:
                    print(f"✅ 找到assistant标记位置: {assistant_start}, 有效标签数: {valid_count}/{len(labels)}")
            else:
                # Fallback: 如果找不到assistant标记，使用关键词搜索
                # 【修复】阶段2和阶段3现在都包含全量文本，应该从 "spatial details:" 开始训练
                if self.training_stage == "spatial-details":
                    search_text = "spatial details:"
                elif self.training_stage in ["full-cot", "reason-closer"]:
                    # 阶段2：完整CoT训练（spatial details + reason + closer）
                    # 从 "spatial details:" 开始训练，保留完整推理链
                    search_text = "spatial details:"
                elif self.training_stage in ["weighted-cot", "closer"]:
                    # 阶段3：完整CoT训练（spatial details + reason + closer）
                    # 从 "spatial details:" 开始训练，通过加权聚焦结论部分
                    search_text = "spatial details:"
                else:
                    search_text = "spatial details:"

                search_tokens = self.processor.tokenizer.encode(search_text, add_special_tokens=False)
                all_positions = []
                for i in range(len(input_ids_list) - len(search_tokens) + 1):
                    if input_ids_list[i:i+len(search_tokens)] == search_tokens:
                        all_positions.append(i)

                if len(all_positions) > 0:
                    # 使用最后一个匹配位置（最可能是target开始位置）
                    target_start_pos = all_positions[-1]

                    # 使用最后一个匹配位置（最可能是target开始位置）
                    labels[:target_start_pos] = -100

                    if idx < 3:
                        valid_count = (labels != -100).sum().item()
                        print(f"✅ 使用关键词搜索，target开始位置: {target_start_pos}, 有效标签数: {valid_count}/{len(labels)}")
                else:
                    # 最后fallback: 使用L_user估计
                    if len(input_ids) > L_user:
                        mask_end = min(L_user + 10, len(input_ids) - 20)
                        labels[:mask_end] = -100
                    else:
                        labels[:L_user] = -100
                    if idx < 3:
                        print(f"⚠️ 使用L_user估计，有效标签数: {(labels != -100).sum().item()}")

            # 确保有足够的有效标签（至少10个token）
            valid_count = (labels != -100).sum().item()
            if valid_count < 10:
                # 如果有效标签太少，保留最后20个token
                labels[:-20] = -100
                labels[-20:] = input_ids[-20:]
                if idx < 3:
                    print(f"⚠️ 有效标签太少，调整为最后20个token")

            # 调试信息：前3个样本打印标签掩码统计
            if idx < 3:
                total_tokens = len(labels)
                masked_tokens = (labels == -100).sum().item()
                valid_tokens = (labels != -100).sum().item()
                print(f"📊 标签掩码统计: 总={total_tokens}, 掩码={masked_tokens}, 有效={valid_tokens} ({valid_tokens/total_tokens*100:.1f}%)")

        except Exception as e:
            print(f"Warning: Error in label masking for sample {idx}: {e}")
            labels = input_ids.clone()
            # 保守估计：只训练最后30%的token
            mask_len = int(len(input_ids) * 0.7)
            labels[:mask_len] = -100

        # 处理pad token
        if hasattr(self.processor.tokenizer, 'pad_token_id') and self.processor.tokenizer.pad_token_id is not None:
            labels[labels == self.processor.tokenizer.pad_token_id] = -100

        # 查找 anchor 位置（使用 Token 序列匹配代替长度估算）
        closer_anchor_pos = -1
        closer_start_pos = -1  # "closer to completion:"的开始位置
        reason_start_pos = -1  # reason部分的开始位置（"\nreason:"之后）
        reason_end_pos = -1  # reason部分的结束位置

        try:
            # [Fix] 使用 Token 序列匹配代替长度估算
            input_ids_list = input_ids.tolist()

            reason_header = self.processor.tokenizer.encode("\nreason:", add_special_tokens=False)
            closer_header = self.processor.tokenizer.encode("\ncloser to completion:", add_special_tokens=False)

            # 简单的子序列查找函数
            def find_seq_pos(full_seq, sub_seq, start_idx=0):
                n, m = len(full_seq), len(sub_seq)
                if m == 0: return -1
                for i in range(start_idx, n - m + 1):
                    if full_seq[i : i+m] == sub_seq:
                        return i
                return -1

            # 1. 定位 Reason 部分
            if reason:
                r_pos = find_seq_pos(input_ids_list, reason_header, target_start_pos)
                if r_pos != -1:
                    reason_start_pos = r_pos + len(reason_header) # 内容开始

            # 2. 定位 Closer 部分
            c_search_start = reason_start_pos if reason_start_pos != -1 else target_start_pos
            c_pos = find_seq_pos(input_ids_list, closer_header, c_search_start)

            if c_pos != -1:
                closer_start_pos = c_pos
                closer_anchor_pos = c_pos + len(closer_header) # 内容开始

                # 如果存在 Reason，Reason 结束于 Closer 开始之前
                if reason_start_pos != -1:
                    reason_end_pos = c_pos - 1

            # [Fix] 统一 Shift 操作 (因为 Label 是 Input 左移一位)
            # Label[i] 对应 Input[i+1] 的预测
            # 我们要加权的是 Input[pos] 产生的 Loss，该 Loss 存储在 Output[pos-1] (即 Shift 后的 Label[pos-1])
            # 所以这里减 1 是对的，但 Trainer 里不能再减
            if closer_anchor_pos > 0: closer_anchor_pos -= 1
            if closer_start_pos > 0: closer_start_pos -= 1
            if reason_start_pos > 0: reason_start_pos -= 1
            if reason_end_pos > 0: reason_end_pos -= 1

        except Exception as e:
            print(f"⚠️ Anchor calculation failed: {e}")
            pass

        # 【阶段1专用】仅监督spatial：精确按spatial文本长度屏蔽后续标签
        if self.training_stage == "spatial-details" and target_start_pos >= 0:
            spatial_seg = f"spatial details: {spatial_details}"
            spatial_len = len(self.processor.tokenizer.encode(spatial_seg, add_special_tokens=False))
            mask_start = target_start_pos + spatial_len
            if mask_start < len(labels):
                labels[mask_start:] = -100
            # 简单校验：前3个样本打印掩码覆盖比例
            if idx < 3:
                total_tokens = len(labels)
                masked_tokens = (labels == -100).sum().item()
                valid_tokens = total_tokens - masked_tokens
                print(f"🔍 [Mask Check][S1] sample={idx} total={total_tokens} masked={masked_tokens} valid={valid_tokens} ({valid_tokens/total_tokens*100:.1f}%)")
                print(f"    target_start={target_start_pos}, spatial_len={spatial_len}, mask_start={mask_start}")

        # 构建返回字典
        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

        # 添加锚点位置信息（如果找到）
        if closer_anchor_pos >= 0:
            result["closer_anchor_pos"] = torch.tensor(closer_anchor_pos, dtype=torch.long)
        if closer_start_pos >= 0:
            result["closer_start_pos"] = torch.tensor(closer_start_pos, dtype=torch.long)  # "closer to completion:"的开始位置
        if reason_start_pos >= 0:
            result["reason_start_pos"] = torch.tensor(reason_start_pos, dtype=torch.long)  # reason部分的开始位置
        if reason_end_pos >= 0:
            result["reason_end_pos"] = torch.tensor(reason_end_pos, dtype=torch.long)  # reason部分的结束位置

        if pixel_values is not None:
            if isinstance(pixel_values, np.ndarray):
                pixel_values = torch.from_numpy(pixel_values)
            pixel_values = pixel_values.to(dtype=torch.float32, device=pixel_values.device)
            result["pixel_values"] = pixel_values
        if image_grid_thw is not None:
            if isinstance(image_grid_thw, np.ndarray):
                image_grid_thw = torch.from_numpy(image_grid_thw)
            image_grid_thw = image_grid_thw.to(dtype=torch.long, device=image_grid_thw.device)
            result["image_grid_thw"] = image_grid_thw

        # 🔥 [严谨性检查] 在加权阶段，验证 anchor 位置（前3个样本打印）
        if self.training_stage == "weighted-cot" and idx < 3:
            if closer_anchor_pos == -1:
                print(f"⚠️ [Anchor Check] Sample {idx} missing 'closer to completion' anchor. target[:80]={target[:80]}...")
            else:
                print(f"🔍 [Anchor Check] Sample {idx} anchor_ok closer_start={closer_start_pos} anchor={closer_anchor_pos} reason_start={reason_start_pos} reason_end={reason_end_pos}")

        return result



class SafeDataCollator:
    """
    严谨版 Data Collator
    专门处理 Qwen2-VL 的变长视觉特征 (pixel_values, image_grid_thw)
    """
    def __init__(self, data_collator):
        self.base_collator = data_collator

    def __call__(self, features):
        # 1. 单独提取 Qwen2-VL 特有的视觉特征，防止 base_collator 报错
        visual_keys = ['pixel_values', 'image_grid_thw', 'video_grid_thw']
        visual_batch = {k: [] for k in visual_keys}

        # 提取自定义定位字段
        anchor_keys = ['closer_anchor_pos', 'closer_start_pos', 'reason_start_pos', 'reason_end_pos']
        anchor_batch = {k: [] for k in anchor_keys}

        text_features = []

        for item in features:
            # 提取视觉特征
            for k in visual_keys:
                if k in item:
                    val = item.pop(k)
                    # 统一转为 Tensor
                    if isinstance(val, np.ndarray):
                        val = torch.from_numpy(val)
                    visual_batch[k].append(val)

            # 提取定位特征
            for k in anchor_keys:
                if k in item:
                    val = item.pop(k)
                    if val is None:
                        val = torch.tensor(-1, dtype=torch.long)
                    elif not isinstance(val, torch.Tensor):
                        val = torch.tensor(val, dtype=torch.long)
                    anchor_batch[k].append(val)
                else:
                    anchor_batch[k].append(torch.tensor(-1, dtype=torch.long))

            text_features.append(item)

        # 2. 使用 HuggingFace 默认 Collator 处理文本 (Padding, Label Masking)
        batch = self.base_collator(text_features)

        # 3. 把视觉特征安全地塞回去
        # Qwen2-VL 要求：batch 中的 pixel_values 是 Flatten 并在 dim=0 拼接的
        if len(visual_batch['pixel_values']) > 0:
            batch['pixel_values'] = torch.cat([v.squeeze(0) if v.dim()==4 else v for v in visual_batch['pixel_values']], dim=0)

        if len(visual_batch['image_grid_thw']) > 0:
            grids = []
            for g in visual_batch['image_grid_thw']:
                # 确保是 2D (N, 3)
                if g.dim() == 1:
                    g = g.unsqueeze(0)
                if g.dim() == 3:
                    g = g.squeeze(0)

                # 🔥 [严谨性检查] 确保包含 Time 维度
                if g.shape[-1] == 2:
                    T = torch.ones((g.shape[0], 1), dtype=g.dtype, device=g.device)
                    g = torch.cat([T, g], dim=1)

                grids.append(g.to(dtype=torch.long))  # 必须是 long

            batch['image_grid_thw'] = torch.cat(grids, dim=0)

        if len(visual_batch['video_grid_thw']) > 0:
            batch['video_grid_thw'] = torch.cat([v.squeeze(0) if v.dim()==3 else v for v in visual_batch['video_grid_thw']], dim=0)

        # 4. 把定位特征塞回去 (stack 起来)
        # 🔥 [修复] 这些字段会被所有 Trainer 使用
        # WeightedFocusTrainer 会使用 pop() 移除它们
        # 标准 Trainer 也需要移除它们，所以我们需要创建一个基础 Trainer 类
        for k, v_list in anchor_batch.items():
            if len(v_list) > 0:
                batch[k] = torch.stack(v_list)

        return batch


# [核心修复] 移除SequentialTrainer，使用原生Trainer，启用数据洗牌

class SafeTrainer(Trainer):
    """
    安全的基础 Trainer，移除自定义参数避免 TypeError
    所有 Trainer 都应该继承这个类，或者使用它作为基础
    """
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # 🔥 避免原地 pop 破坏 batch：构造干净副本传给模型
        custom_keys = {"closer_anchor_pos", "closer_start_pos", "reason_start_pos", "reason_end_pos"}
        clean_inputs = {k: v for k, v in inputs.items() if k not in custom_keys}
        return super().compute_loss(model, clean_inputs, return_outputs, num_items_in_batch)

    def _move_model_to_device(self, model, device):
        """
        修复 device_map + meta tensor 报错:
        - 如果模型已带有 hf_device_map，说明 from_pretrained 已经完成分配，
          直接跳过 Trainer 的二次 model.to(device) 以避免
          "Cannot copy out of meta tensor"。
        """
        hf_device_map = getattr(model, "hf_device_map", None)
        if hf_device_map:
            print("   🔧 检测到 device_map，跳过 Trainer 默认的 model.to(device)")
            return model
        return super()._move_model_to_device(model, device)

class WeightedFocusTrainer(SafeTrainer):
    """
    严谨版加权 Trainer
    1. 物理移除自定义参数，修复 TypeError
    2. 使用加权归一化 (Weighted Normalization)，防止梯度爆炸
    """
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # 🔥 避免原地 pop：提取自定义字段并构造干净输入
        closer_anchor_pos = inputs.get("closer_anchor_pos", None)
        closer_start_pos = inputs.get("closer_start_pos", None)
        reason_end_pos = inputs.get("reason_end_pos", None)
        custom_keys = {"closer_anchor_pos", "closer_start_pos", "reason_start_pos", "reason_end_pos"}
        clean_inputs = {k: v for k, v in inputs.items() if k not in custom_keys}

        labels = clean_inputs.get("labels")

        # 1. 前向传播（只传入干净的标准参数，避免 TypeError）
        outputs = model(**clean_inputs)
        logits = outputs.get("logits")

        # 2. 准备计算 Loss (Shift操作)
        # Causal LM 的特性：预测下一个 token
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        # 展平以便计算
        bs, seq_len, vocab_size = shift_logits.shape
        shift_logits = shift_logits.view(-1, vocab_size)
        shift_labels = shift_labels.view(-1)

        # 3. 计算 Element-wise Loss (不进行 reduction)
        loss_fct = torch.nn.CrossEntropyLoss(reduction='none', ignore_index=-100)
        token_losses = loss_fct(shift_logits, shift_labels)

        # 4. 构建权重矩阵
        # 默认权重为 1.0
        weights = torch.ones_like(token_losses)

        # 获取训练阶段配置（优先使用动态 curriculum 的阶段）
        training_stage = getattr(self, 'train_dataset', None)
        if training_stage and hasattr(self.train_dataset, "training_stage"):
            training_stage = self.train_dataset.training_stage
        else:
            training_stage = getattr(self.args, 'training_stage', 'weighted-cot')

        # 设置聚焦权重（Stage2 不加权，Stage3 温和加权）
        if training_stage in ["weighted-cot", "closer"]:
            focus_weight = 10.0  # 阶段3：结论加权 10x
            reason_weight = 3.0  # 阶段3：reason部分也加权 3x
        elif training_stage in ["full-cot", "reason-closer"]:
            focus_weight = 1.0   # 阶段2：结论不加权
            reason_weight = 2.0  # 阶段2：reason部分加权 2x，确保reason被充分学习
        else:
            focus_weight = 1.0
            reason_weight = 1.0

        # 如果权重 > 1.0，则应用加权逻辑
        if focus_weight > 1.0 or reason_weight > 1.0:
            # 将展平的维度还原回 (batch, seq_len) 以便按样本处理
            weights = weights.view(bs, seq_len)
            shift_labels = shift_labels.view(bs, seq_len)

            # 处理每个样本的加权区域
            for i in range(bs):
                # 确定加权的起始和结束位置
                start_idx = -1
                end_idx = seq_len - 1

                # 策略 A: 使用预计算的 anchor (最准确)
                if closer_anchor_pos is not None:
                    # 注意：inputs 中的 pos 是针对原始序列的，现在 shift 了一位，所以要 -1
                    # 但为了安全，我们重新校验一下
                    raw_pos = -1
                    if isinstance(closer_anchor_pos, torch.Tensor):
                        # 处理 batch 维度
                        if closer_anchor_pos.numel() > i:
                            raw_pos = closer_anchor_pos[i].item()

                    if raw_pos > 0 and raw_pos < seq_len + 1:
                        # [Fix] 移除再次 -1 的操作，直接使用 dataset 传来的准确索引
                        start_idx = max(0, raw_pos)

                # 策略 B: 如果没有 anchor，回退到 heuristic (倒数 15 个 token)
                if start_idx == -1:
                    valid_tokens = (shift_labels[i] != -100).nonzero()
                    if len(valid_tokens) > 0:
                        last_valid_idx = valid_tokens[-1].item()
                        start_idx = max(0, last_valid_idx - 15)
                        end_idx = last_valid_idx

                # 应用权重到closer部分
                if start_idx != -1 and focus_weight > 1.0:
                    # 确保只对非 ignore_index 的区域加权
                    mask = shift_labels[i, start_idx : end_idx + 1] != -100
                    if mask.any():
                        weights[i, start_idx : end_idx + 1][mask] = focus_weight

                # 应用权重到reason部分（如果reason_weight > 1.0）
                if reason_weight > 1.0:
                    reason_start_idx = -1
                    reason_end_idx = -1

                    # 使用准确的reason_start_pos和reason_end_pos（从__getitem__中计算）
                    reason_start_pos_tensor = inputs.get("reason_start_pos", None)
                    reason_end_pos_tensor = inputs.get("reason_end_pos", None)

                    if reason_start_pos_tensor is not None and isinstance(reason_start_pos_tensor, torch.Tensor):
                        if reason_start_pos_tensor.numel() > i:
                            reason_start_idx = reason_start_pos_tensor[i].item()

                    if reason_end_pos_tensor is not None and isinstance(reason_end_pos_tensor, torch.Tensor):
                        if reason_end_pos_tensor.numel() > i:
                            reason_end_idx = reason_end_pos_tensor[i].item()

                    # 确保reason_start_idx和reason_end_idx都有效
                    if reason_start_idx >= 0 and reason_end_idx > reason_start_idx:
                        # 确保索引在有效范围内
                        reason_start_idx = max(0, min(reason_start_idx, seq_len - 1))
                        reason_end_idx = max(reason_start_idx + 1, min(reason_end_idx, seq_len - 1))

                        # 应用权重到reason部分
                        mask = shift_labels[i, reason_start_idx : reason_end_idx + 1] != -100
                        if mask.any():
                            weights[i, reason_start_idx : reason_end_idx + 1][mask] = reason_weight
                            if i == 0:  # 第一个样本打印调试信息
                                print(f"🔍 [Reason Weight] Sample {i}: reason_start={reason_start_idx}, reason_end={reason_end_idx}, weight={reason_weight}")

            # 重新展平
            weights = weights.view(-1)

        # 5. 🔥 [核心修复 2] 严谨的 Loss 归一化
        # 我们只计算非 padding 部分的 loss
        padding_mask = (shift_labels != -100).float()

        # 分子：加权后的总 Loss
        numerator = (token_losses * padding_mask * weights).sum()

        # 分母：权重的总和 (Normalization term)
        # 这非常重要！如果只除以 token 数量，权重大会导致 Loss 变大 50 倍，梯度会爆炸
        # 除以权重和可以将 Loss 拉回正常的数值范围 (e.g., 2.0 - 4.0)，让 LR Scheduler 正常工作
        denominator = (padding_mask * weights).sum() + 1e-8

        weighted_loss = numerator / denominator

        return (weighted_loss, outputs) if return_outputs else weighted_loss

class GradientNaNCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        if model is None:
            return

        # 检查NaN和Inf梯度
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                grad = p.grad.data
                if torch.isnan(grad).any():
                    print(f"NaN grad at {name}, replacing with zeros")
                    p.grad.data = torch.where(torch.isnan(grad), torch.zeros_like(grad), grad)
                elif torch.isinf(grad).any():
                    print(f"Inf grad at {name}, replacing with zeros")
                    p.grad.data = torch.where(torch.isinf(grad), torch.zeros_like(grad), grad)

                # 只检查梯度范数是否异常，不进行手动裁剪
                grad_norm = grad.norm()
                if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                    print(f"Invalid grad norm at {name}: {grad_norm.item()}, zeroing")
                    p.grad.data = torch.zeros_like(grad)


class EpochCheckpointCallback(TrainerCallback):
    """在指定轮次保存checkpoint的回调函数 - 增强版"""
    def __init__(self, save_epochs, output_dir):
        self.save_epochs = save_epochs
        self.output_dir = output_dir
        self.saved_epochs = set()
        self.epoch_stats = {}  # 记录每个epoch的统计信息

    def on_epoch_end(self, args, state, control, **kwargs):
        current_epoch = int(state.epoch)

        # 记录当前epoch的统计信息
        if hasattr(state, 'log_history') and state.log_history:
            latest_log = state.log_history[-1]
            self.epoch_stats[current_epoch] = {
                'loss': latest_log.get('loss', 0),
                'learning_rate': latest_log.get('learning_rate', 0),
                'grad_norm': latest_log.get('grad_norm', 0),
                'step': latest_log.get('step', 0)
            }

        # 保存指定轮次的checkpoint
        if current_epoch in self.save_epochs and current_epoch not in self.saved_epochs:
            # 创建特定轮次的保存目录
            epoch_dir = os.path.join(self.output_dir, f"checkpoint-epoch-{current_epoch}")
            os.makedirs(epoch_dir, exist_ok=True)

            # 保存模型
            trainer = kwargs.get('trainer')
            if trainer and trainer.model:
                try:
                    # 使用trainer.save_model保存LoRA适配器
                    # 这会自动保存PeftModel的adapter权重
                    trainer.save_model(epoch_dir)

                    # 验证是否成功保存
                    adapter_file = os.path.join(epoch_dir, "adapter_model.safetensors")
                    adapter_config = os.path.join(epoch_dir, "adapter_config.json")

                    if os.path.exists(adapter_file) or os.path.exists(adapter_config):
                        # 保存epoch统计信息
                        stats_file = os.path.join(epoch_dir, f"epoch_{current_epoch}_stats.json")
                        with open(stats_file, 'w', encoding='utf-8') as f:
                            json.dump(self.epoch_stats[current_epoch], f, indent=2, ensure_ascii=False)

                        print(f"💾 已保存第 {current_epoch} 轮的checkpoint到: {epoch_dir}")
                        print(f"📊 Epoch {current_epoch} 统计: Loss={self.epoch_stats[current_epoch]['loss']:.4f}, LR={self.epoch_stats[current_epoch]['learning_rate']:.2e}")
                        self.saved_epochs.add(current_epoch)
                    else:
                        print(f"⚠️ 警告: 第 {current_epoch} 轮的checkpoint保存失败，adapter文件不存在")
                        print(f"   检查目录: {epoch_dir}")
                except Exception as e:
                    print(f"⚠️ 警告: 保存第 {current_epoch} 轮的checkpoint时出错: {e}")
                    import traceback
                    traceback.print_exc()

        # 每5个epoch打印一次进度
        if current_epoch % 5 == 0:
            print(f"📈 训练进度: Epoch {current_epoch}, Loss={self.epoch_stats.get(current_epoch, {}).get('loss', 'N/A')}")

class OverfittingCallback(TrainerCallback):
    """
    🔥 [修复版] 增加了“阶段锁”：
    只有在最后一个阶段 (weighted-cot) 才允许检查过拟合/收敛。
    前两个阶段无论 Loss 多平稳，都强制继续跑，确保 Curriculum 流程不中断。
    """
    def __init__(self, train_dataset, target_accuracy=0.95):
        self.train_dataset = train_dataset  # 持有 Dataset 引用，用于查当前阶段
        self.target_accuracy = target_accuracy
        self.best_loss = float('inf')
        self.patience_counter = 0
        self.patience = 200  # 小数据集需要更多耐心
        self.overfitting_threshold = 0.001  # Loss 波动标准差阈值
        self.loss_history = []  # 记录loss历史
        self.min_loss_threshold = 0.1  # 只有在loss本身足够低时才考虑“收敛”

    def on_step_end(self, args, state, control, **kwargs):
        # 🔒 阶段锁：只在 weighted-cot 阶段启用早停逻辑
        current_stage = getattr(self.train_dataset, "training_stage", "unknown")
        if current_stage != "weighted-cot":
            self.patience_counter = 0
            return

        # ================= 以下逻辑只在 Stage 3 (weighted-cot) 生效 =================

        current_loss = None
        if hasattr(state, 'log_history') and state.log_history:
            latest_log = state.log_history[-1]
            if 'loss' in latest_log:
                current_loss = latest_log['loss']
                self.loss_history.append(current_loss)

                # 只保留最近50步的loss历史
                if len(self.loss_history) > 50:
                    self.loss_history = self.loss_history[-50:]

                # 检查loss是否下降
                if current_loss < self.best_loss:
                    self.best_loss = current_loss
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1

        # 检测 Loss 波动极小（收敛）的情况
        if current_loss is not None and current_loss < self.min_loss_threshold and len(self.loss_history) >= 20:
            recent_losses = self.loss_history[-20:]
            loss_std = np.std(recent_losses)
            if loss_std < self.overfitting_threshold:
                print(f"🎯 [Stage 3] 检测到收敛：loss={current_loss:.4f}, std={loss_std:.6f}，停止训练")
                control.should_training_stop = True
                return

        # Patience 早停（仅在 Stage 3 生效）
        if self.patience_counter >= self.patience:
            print(f"⏰ [Stage 3] 训练已进行{self.patience}步无改善，提前停止训练")
            control.should_training_stop = True


class CurriculumCallback(TrainerCallback):
    """单循环课程学习：按epoch动态切换dataset的training_stage"""
    def __init__(self, train_dataset):
        self.train_dataset = train_dataset
    def on_epoch_begin(self, args, state, control, **kwargs):
        current_epoch = int(state.epoch)
        if hasattr(self.train_dataset, "set_epoch"):
            self.train_dataset.set_epoch(current_epoch)


class LossCurveCallback(TrainerCallback):
    """损失曲线监控回调函数，支持TensorBoard和matplotlib"""
    def __init__(self, output_dir, save_every_n_steps=50, log_every_n_steps=5, use_tensorboard=True):
        self.output_dir = output_dir
        self.save_every_n_steps = save_every_n_steps
        self.log_every_n_steps = log_every_n_steps  # 每几步记录一次loss
        self.use_tensorboard = use_tensorboard
        self.step_count = 0

        # 存储损失数据
        self.train_losses = []
        self.lm_losses = []
        self.classification_losses = []
        self.steps = []

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        # 初始化TensorBoard
        if self.use_tensorboard:
            tensorboard_dir = os.path.join(output_dir, "tensorboard")
            os.makedirs(tensorboard_dir, exist_ok=True)
            self.writer = SummaryWriter(tensorboard_dir)
            print(f"📊 TensorBoard日志目录: {tensorboard_dir}")
        else:
            self.writer = None

        # 设置matplotlib后端
        plt.switch_backend('Agg')  # 使用非交互式后端

    def on_step_end(self, args, state, control, **kwargs):
        self.step_count += 1

        # 收集损失数据
        if hasattr(state, 'log_history') and state.log_history:
            latest_log = state.log_history[-1]

            if 'loss' in latest_log:
                loss_value = latest_log['loss']
                self.train_losses.append(loss_value)
                self.steps.append(self.step_count)

                # 记录到TensorBoard
                if self.writer is not None:
                    self.writer.add_scalar('Loss/Training_Loss', loss_value, self.step_count)

                # 每几步记录一次loss到控制台
                if self.step_count % self.log_every_n_steps == 0:
                    print(f"📊 Step {self.step_count}: Loss = {loss_value:.6f}")

            if 'lm_loss' in latest_log:
                lm_loss_value = latest_log['lm_loss']
                self.lm_losses.append(lm_loss_value)

                # 记录到TensorBoard
                if self.writer is not None:
                    self.writer.add_scalar('Loss/Language_Modeling_Loss', lm_loss_value, self.step_count)

            if 'classification_loss' in latest_log:
                classification_loss_value = latest_log['classification_loss']
                self.classification_losses.append(classification_loss_value)

                # 记录到TensorBoard
                if self.writer is not None:
                    self.writer.add_scalar('Loss/Classification_Loss', classification_loss_value, self.step_count)

            if 'classification_accuracy' in latest_log:
                accuracy_value = latest_log['classification_accuracy']

                # 记录到TensorBoard
                if self.writer is not None:
                    self.writer.add_scalar('Accuracy/Classification_Accuracy', accuracy_value, self.step_count)
        else:
            # 如果没有log_history，尝试从kwargs中获取损失信息
            if 'logs' in kwargs:
                logs = kwargs['logs']
                if 'loss' in logs:
                    loss_value = logs['loss']
                    self.train_losses.append(loss_value)
                    self.steps.append(self.step_count)

                    if self.writer is not None:
                        self.writer.add_scalar('Loss/Training_Loss', loss_value, self.step_count)

        # 定期保存损失曲线
        if self.step_count % self.save_every_n_steps == 0:
            self._save_loss_curves()

        # 强制刷新TensorBoard写入
        if self.writer is not None:
            self.writer.flush()

        # 每10步打印一次进度
        if self.step_count % 10 == 0:
            print(f"📊 已记录 {self.step_count} 步到TensorBoard")

    def on_epoch_end(self, args, state, control, **kwargs):
        # 每个epoch结束时保存损失曲线
        self._save_loss_curves()

        # 计算epoch级别的统计信息
        epoch = kwargs.get('epoch', 0)

        if self.train_losses:
            recent_losses = self.train_losses[-10:]  # 最近10步的平均损失
            avg_loss = sum(recent_losses) / len(recent_losses)
            print(f"📊 Epoch {epoch} - 最近平均损失: {avg_loss:.4f}")

            # 记录epoch级别的损失到TensorBoard
            if self.writer is not None:
                self.writer.add_scalar('Epoch/Training_Loss', avg_loss, epoch)


        # 记录学习率到TensorBoard
        if self.writer is not None and hasattr(args, 'learning_rate'):
            self.writer.add_scalar('Hyperparameters/Learning_Rate', args.learning_rate, epoch)

        # 记录梯度范数和学习率到TensorBoard（从log_history获取）
        if hasattr(state, 'log_history') and state.log_history:
            latest_log = state.log_history[-1]

            # 记录梯度范数到TensorBoard
            if self.writer is not None and 'grad_norm' in latest_log:
                self.writer.add_scalar('Gradients/Gradient_Norm', latest_log['grad_norm'], self.step_count)

            # 记录学习率到TensorBoard
            if self.writer is not None and 'learning_rate' in latest_log:
                self.writer.add_scalar('Hyperparameters/Current_Learning_Rate', latest_log['learning_rate'], self.step_count)

    def _save_loss_curves(self):
        """保存损失曲线图"""
        if not self.train_losses:
            return

        # 创建子图
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        fig.suptitle(f'Training Progress - Step {self.step_count}', fontsize=16)

        # 1. 训练损失曲线
        axes[0].plot(self.steps, self.train_losses, 'b-', linewidth=1, alpha=0.7)
        axes[0].set_title('Training Loss')
        axes[0].set_xlabel('Step')
        axes[0].set_ylabel('Loss')
        axes[0].grid(True, alpha=0.3)

        # 2. 语言建模损失
        if self.lm_losses:
            axes[1].plot(self.steps[:len(self.lm_losses)], self.lm_losses, 'g-', linewidth=1, alpha=0.7)
            axes[1].set_title('Language Modeling Loss')
            axes[1].set_xlabel('Step')
            axes[1].set_ylabel('LM Loss')
            axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        # 保存图片
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(self.output_dir, f'loss_curves_step_{self.step_count}_{timestamp}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"📈 损失曲线已保存: {save_path}")

    def close(self):
        """关闭TensorBoard writer"""
        if self.writer is not None:
            self.writer.close()
            print("📊 TensorBoard writer已关闭")







def run_auto_training(args):
    """自动连续运行四个训练阶段 - 修复LoRA连续训练逻辑"""
    # 根据表格的四个阶段：监督Spatial details、监督Spatial details+Reason、输出reason+tag/监督tag、完整集成
    stages = ["spatial-details", "full-cot", "weighted-cot"]

    # 每个阶段的epoch配置使用全局 STAGE_EPOCHS
    stage_epochs = dict(STAGE_EPOCHS)

    # 根据新的epoch配置调整保存节点
    stage_save_epochs = {
        "spatial-details": [3],          # 阶段1: 最后一轮保存
        "full-cot": [3, 6],              # 阶段2: 中点和最后一轮保存
        "weighted-cot": [3, 6],          # 阶段3: 中点和最后一轮保存
        # 兼容旧命名
        "reason-closer": [3, 6],
        "closer": [3, 6],
    }

    base_output_dir = args.output_dir

    def _find_latest_checkpoint(stage_dir: str):
        """在阶段输出目录下查找最新的checkpoint-*子目录"""
        if not stage_dir or not os.path.isdir(stage_dir):
            return None
        subdirs = [
            os.path.join(stage_dir, d)
            for d in os.listdir(stage_dir)
            if d.startswith("checkpoint-") and os.path.isdir(os.path.join(stage_dir, d))
        ]
        if not subdirs:
            return None
        # 按数字排序，取最大
        def _step(d):
            try:
                return int(d.split("-")[-1])
            except Exception:
                return -1
        subdirs.sort(key=_step)
        return subdirs[-1]

    # 记录上一阶段的LoRA适配器路径
    previous_lora_path = None

    for i, stage in enumerate(stages):
        current_epochs = stage_epochs.get(stage, 0)
        print(f"\n{'='*80}")
        print(f"🎯 第 {i+1}/3 阶段：{stage.upper()} - {current_epochs} epochs (save at: {stage_save_epochs.get(stage, [])})")
        print(f"{'='*80}")

        if current_epochs <= 0:
            print(f"⏩ 跳过阶段 {stage.upper()} (epochs=0)")
            continue

        # 创建当前阶段的参数副本
        stage_args = argparse.Namespace(**vars(args))
        stage_args.training_stage = stage
        stage_args.epochs = current_epochs
        stage_args.save_epochs = stage_save_epochs.get(stage, [])
        stage_args.output_dir = os.path.join(base_output_dir, f"{stage}")

        # ⚠️ 重要：跨阶段时只继承上一阶段的 LoRA 权重，不恢复 optimizer/scheduler 状态
        # resume_from_checkpoint 仅用于“同一阶段中断后的继续训练”，
        # 在自动多阶段流程中必须显式置为 None，避免 Step 计数和 LR 日程错乱或直接跳过阶段。
        stage_args.resume_from_checkpoint = None

        # [修复] 后续阶段使用更小的 warmup_ratio，快速进入状态
        if i > 0:  # 如果不是第一阶段
            # full-cot阶段使用稍短warmup；weighted-cot阶段进一步降低，避免破坏已收敛的推理能力
            if stage == "weighted-cot":
                stage_args.warmup_ratio = 0.01
            else:
                stage_args.warmup_ratio = 0.03
            print(f"📊 阶段 {i+1} 使用 warmup_ratio={stage_args.warmup_ratio} (缩短/降低热身比例)")

        # 创建输出目录
        os.makedirs(stage_args.output_dir, exist_ok=True)

        try:
            # 运行单个训练阶段，传入上一阶段的LoRA路径
            run_single_stage(stage_args, lora_adapter_to_load=previous_lora_path, resume_from_checkpoint=stage_args.resume_from_checkpoint)
            print(f"✅ {stage.upper()} 阶段训练完成！")

            # 检查训练是否真正完成（验证输出目录中是否有adapter_model）
            adapter_path = os.path.join(stage_args.output_dir, "adapter_model.safetensors")
            if not os.path.exists(adapter_path):
                print(f"⚠️ 警告：未找到训练输出文件 {adapter_path}")
                print(f"⚠️ {stage.upper()} 阶段可能未正常完成，但继续下一阶段")

            # 更新下一阶段要加载的LoRA路径
            previous_lora_path = stage_args.output_dir

            # [修复] 温和清理显存，防止阶段间OOM
            # 注意：只清理当前进程的未使用缓存，不会影响其他正在运行的训练任务
            import gc
            del stage_args
            gc.collect()
            if torch.cuda.is_available():
                # 只清理当前进程的缓存，不影响其他进程
                # torch.cuda.empty_cache() 只释放未使用的缓存，不会影响其他进程正在使用的显存
                torch.cuda.empty_cache()
                # 不调用 synchronize()，避免阻塞其他进程
                current_memory = torch.cuda.memory_allocated(0) / 1024**3
                print(f"🧹 阶段间显存已清理（当前进程占用: {current_memory:.2f} GB）")

        except KeyboardInterrupt:
            print(f"\n⚠️ 用户中断训练")
            raise
        except Exception as e:
            import traceback
            print(f"❌ {stage.upper()} 阶段训练失败:")
            print(f"错误信息: {str(e)}")
            print(f"错误类型: {type(e).__name__}")
            print("\n完整错误堆栈:")
            traceback.print_exc()

            # 询问是否继续（在自动模式下默认不继续）
            print(f"\n⚠️ {stage.upper()} 阶段训练遇到错误")
            print("建议：检查错误信息，修复后重新运行")
            print("由于错误，停止自动训练流程")
            raise  # 重新抛出异常，停止训练

    print(f"\n🎉 所有训练阶段完成！")
    print(f"📁 总输出目录: {base_output_dir}")
    print(f"📁 各阶段子目录:")
    for stage in stages:
        stage_dir = os.path.join(base_output_dir, f"{stage}")
        print(f"  - {stage} ({stage_epochs[stage]} epochs): {stage_dir}")


def run_single_stage(args, lora_adapter_to_load=None, resume_from_checkpoint=None):
    """
    运行单个训练阶段的核心逻辑 - 修复LoRA连续训练

    Args:
        args: 当前阶段的参数
        lora_adapter_to_load (str, optional): 需要加载的上一阶段LoRA适配器路径
    """
    # 使用GPU 0
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    # 额外的内存优化设置
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:512"

    # 🔧 修复：温和的显存清理（只清理当前进程，不影响其他训练任务）
    if torch.cuda.is_available():
        # 只清理当前进程的未使用缓存
        # 注意：torch.cuda.empty_cache() 只释放未使用的缓存，不会影响其他进程正在使用的显存
        torch.cuda.empty_cache()
        # 不调用 synchronize()，避免阻塞其他进程
        # 强制Python垃圾回收
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        current_memory = torch.cuda.memory_allocated(0) / 1024**3
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"🧹 GPU显存已清理（当前进程占用: {current_memory:.2f} GB / 总显存: {total_memory:.2f} GB）")

    # 初始化accelerator（如果可用且启用）
    if ACCELERATE_AVAILABLE and args.accelerate:
        accelerator = Accelerator()
        print(f"Using accelerate for distributed training")
        device = accelerator.device
        use_cuda = device.type == 'cuda'
    else:
        accelerator = None
        use_cuda = torch.cuda.is_available()
        device = torch.device('cuda:0' if use_cuda else 'cpu')
        print(f"Not using accelerate. Device will be set manually.")

    # [禁用量化] RTX 5090不兼容bitsandbytes，完全禁用量化
    quantization_config = None
    print("⚠️  已禁用量化（RTX 5090兼容性问题），使用bfloat16精度模型")

    # [显存优化] 使用 bfloat16，这对于 QLoRA 的稳定性至关重要
    # 如果你的显卡不支持 bf16 (如 V100, 2080Ti)，请改为 torch.float16 并且在 TrainingArguments 中设置 bf16=False, fp16=True
    dtype = torch.bfloat16  # [修复] 统一使用 bfloat16
    print(f"Using device: {device}, dtype: {dtype}")

    # 显示GPU信息
    if use_cuda:
        pass

    # 加载processor - 使用英文tokenizer
    processor = AutoProcessor.from_pretrained(args.model_path, use_fast=True)

    # 1. 从原始基础模型加载（不使用量化）
    print(f"🔄 从原始基础模型加载: {args.model_path}")
    try:
        # 尝试在GPU上加载
        if quantization_config is not None:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    args.model_path,
                    quantization_config=quantization_config,
                    device_map="auto",
                    torch_dtype=dtype,
                    use_cache=False,
                    attn_implementation="eager",
                    low_cpu_mem_usage=True,
            )
        else:
            # 🔧 修复：使用device_map={"": device}直接加载到GPU，避免手动移动导致的OOM
            print(f"   使用device_map={{'': '{device}'}}直接加载到GPU...")
            try:
                # 优先尝试直接加载到指定GPU
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                        args.model_path,
                        device_map={"": device},  # 明确指定所有参数到指定设备
                        torch_dtype=dtype,
                        use_cache=False,
                        attn_implementation="eager",
                        low_cpu_mem_usage=True,
                )
                print("   ✅ 模型已直接加载到GPU")
            except Exception as e_direct:
                print(f"   ⚠️  直接加载到GPU失败: {e_direct}")
                print("   尝试使用device_map='auto'...")
                try:
                    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                            args.model_path,
                            device_map="auto",  # 自动分配
                            torch_dtype=dtype,
                            use_cache=False,
                            attn_implementation="eager",
                            low_cpu_mem_usage=True,
                    )
                    print("   ✅ 模型已自动加载到GPU (auto)")
                except Exception as e_auto:
                    raise e_auto
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "CUDA out of memory" in str(e):
            print(f"⚠️  GPU显存不足，尝试清理当前进程的缓存...")
            # 温和清理：只清理当前进程的未使用缓存，不影响其他进程
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            # 不调用 synchronize()，避免阻塞其他进程
            # 等待一下让显存释放
            import time
            time.sleep(2)
            # 再次尝试，这次使用CPU加载
            print("   尝试在CPU上加载，然后分批移到GPU...")
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    args.model_path,
                    device_map="cpu",
                    torch_dtype=dtype,
                    use_cache=False,
                    attn_implementation="eager",
                    low_cpu_mem_usage=True,
            )
            # 如果CPU加载成功，尝试移到GPU（可能会失败，但至少可以继续）
            try:
                model = model.to(device)
                print("   ✅ 模型已移到GPU")
            except RuntimeError as e2:
                print(f"   ⚠️  无法移到GPU: {e2}")
                print("   ⚠️  模型将在CPU上运行（可能很慢）")
                device = torch.device('cpu')
        elif "no kernel image" in str(e) or "CUDA error" in str(e):
            print(f"⚠️  GPU加载失败，使用CPU加载...")
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    args.model_path,
                    device_map="cpu",
                    torch_dtype=dtype,
                    use_cache=False,
                    attn_implementation="eager",
                    low_cpu_mem_usage=True,
            )
            print("   ⚠️  模型在CPU上，训练将使用CPU（可能很慢）")
            device = torch.device('cpu')
        else:
            raise

    # 修复 loss_type 警告
    if hasattr(model.config, 'loss_type'):
        model.config.loss_type = "ForCausalLMLoss"

    # 2. 准备模型（不使用量化时不需要prepare_model_for_kbit_training）
    if quantization_config is not None:
        try:
            model = prepare_model_for_kbit_training(model)
            print(f"✅ 模型已准备进行kbit训练")
        except RuntimeError as e:
            if "no kernel image" in str(e) or "CUDA error" in str(e):
                print(f"⚠️  prepare_model_for_kbit_training失败，跳过...")
                if hasattr(model, 'gradient_checkpointing_enable'):
                    model.gradient_checkpointing_enable()
            else:
                raise
    else:
        # 不使用量化时，启用梯度检查点
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
            print(f"✅ 模型已准备（无量化模式）")

    # 优先：如果显式提供 init_lora_path，则直接加载该LoRA适配器作为初始化
    init_lora = getattr(args, "init_lora_path", None)
    if init_lora and os.path.exists(os.path.join(init_lora, "adapter_model.safetensors")):
        print(f"🔄 使用显式提供的初始LoRA: {init_lora}")
        from peft import PeftModel
        try:
            model = PeftModel.from_pretrained(model, init_lora, is_trainable=True)
            for name, param in model.named_parameters():
                if 'lora_' in name:
                    param.requires_grad = True
            # [修复] 确保输入梯度开启（针对 gradient checkpointing）
            if hasattr(model, 'enable_input_require_grads'):
                model.enable_input_require_grads()
            print(f"✅ 已加载初始LoRA适配器")
        except Exception as e:
            print(f"❌ 加载初始LoRA失败: {e}")
            raise
    # 关键修复：如果使用resume_from_checkpoint且checkpoint中有adapter
    # 直接加载checkpoint的adapter（包含完整第二阶段权重）
    # trainer在resume时不会重新加载adapter，因为我们已经加载了
    elif resume_from_checkpoint and os.path.exists(os.path.join(resume_from_checkpoint, "adapter_model.safetensors")):
        print(f"✅ Checkpoint中包含LoRA适配器，直接加载: {resume_from_checkpoint}")
        from peft import PeftModel
        try:
            # 直接从checkpoint加载LoRA适配器（包含第二阶段完整权重）
            model = PeftModel.from_pretrained(model, resume_from_checkpoint, is_trainable=True)
            print(f"✅ 已从checkpoint加载LoRA适配器（包含完整第二阶段权重）")
            # 确保所有LoRA参数都是可训练的
            for name, param in model.named_parameters():
                if 'lora_' in name:
                    param.requires_grad = True
            # [修复] 确保输入梯度开启（针对 gradient checkpointing）
            if hasattr(model, 'enable_input_require_grads'):
                model.enable_input_require_grads()
            # 标记已加载，跳过后续的lora_adapter_to_load加载
            lora_adapter_to_load = None
            # 重要：验证权重是否正确加载（检查一个LoRA参数的值）
            try:
                lora_param = None
                for name, param in model.named_parameters():
                    if 'lora_A' in name or 'lora_B' in name:
                        lora_param = param
                        print(f"📊 验证：LoRA参数 {name} 的统计信息: mean={param.data.mean().item():.6f}, std={param.data.std().item():.6f}")
                        break
                if lora_param is None:
                    print(f"⚠️ 警告：未找到LoRA参数进行验证")
            except Exception as e:
                print(f"⚠️ 验证权重时出错: {e}")
            print(f"📝 已加载checkpoint的LoRA权重，trainer在resume时只会恢复optimizer/scheduler状态")
        except RuntimeError as e:
            print(f"❌ 从checkpoint加载LoRA失败: {e}")
            raise
    elif lora_adapter_to_load and os.path.exists(os.path.join(lora_adapter_to_load, "adapter_model.safetensors")):
        print(f"🔄 加载上一阶段的LoRA适配器: {lora_adapter_to_load}")
        from peft import PeftModel
        # 在加载LoRA之前清理GPU缓存，避免显存不足
        if use_cuda:
            torch.cuda.empty_cache()
            print(f"   🧹 已清理GPU缓存")
        try:
            # 尝试在GPU上加载
            model = PeftModel.from_pretrained(model, lora_adapter_to_load, is_trainable=True)
        except RuntimeError as e:
            if "no kernel image" in str(e) or "CUDA error" in str(e) or "out of memory" in str(e).lower():
                print(f"⚠️  GPU加载LoRA失败，在CPU上加载...")
                # 临时移到CPU加载
                original_device = next(model.parameters()).device
                model = model.cpu()
                if use_cuda:
                    torch.cuda.empty_cache()  # 清理GPU缓存
                model = PeftModel.from_pretrained(model, lora_adapter_to_load, is_trainable=True)
                # 移回原设备
                if original_device.type == 'cuda':
                    try:
                        # 再次清理缓存后再移回GPU
                        if use_cuda:
                            torch.cuda.empty_cache()
                        model = model.to(original_device)
                        if use_cuda:
                            torch.cuda.empty_cache()  # 移回后再次清理
                        print(f"   ✅ LoRA适配器已移回GPU")
                    except RuntimeError as e2:
                        print(f"   ⚠️  无法移回GPU，保持在CPU: {e2}")
                        device = torch.device('cpu')
                else:
                    print(f"   ✅ LoRA适配器已在CPU")
            else:
                raise

        # [核心修复] 确保所有LoRA参数都是可训练的
        for name, param in model.named_parameters():
            if 'lora_' in name:
                param.requires_grad = True

        # [修复] 确保输入梯度开启（针对 gradient checkpointing）
        if hasattr(model, 'enable_input_require_grads'):
            model.enable_input_require_grads()

        print(f"✅ 成功加载LoRA适配器，继续训练...")
    else:
        if args.training_stage != "spatial-details":
            print(f"⚠️ 上一阶段LoRA适配器未找到，从零开始训练LoRA: {args.training_stage}")

        print(f"🔄 创建新的LoRA配置: {args.training_stage}")
        lora_config = LoraConfig(
                r=LORA_CONFIG["r"],
                lora_alpha=LORA_CONFIG["lora_alpha"],
                target_modules=LORA_CONFIG["target_modules"],
                lora_dropout=LORA_CONFIG["lora_dropout"],
                    bias=LORA_CONFIG["bias"],
                    task_type=LORA_CONFIG["task_type"],
            )
        model = get_peft_model(model, lora_config)
        # [修复] 确保输入梯度开启（针对 gradient checkpointing）
        if hasattr(model, 'enable_input_require_grads'):
            model.enable_input_require_grads()
        print(f"✅ 成功创建新的LoRA适配器")

    # 打印可训练参数
    model.print_trainable_parameters()

    # 创建训练数据集
    # 优先使用train_files，如果没有则使用img1_img2_files和equal_files（兼容旧配置）
    train_files = getattr(args, "train_files", None)
    img1_img2_files = getattr(args, "img1_img2_files", [])
    equal_files = getattr(args, "equal_files", [])

    # 解析 target_counts
    target_counts = {}
    raw_target_counts = getattr(args, "target_counts", None)
    if raw_target_counts:
        try:
            for seg in raw_target_counts.split(","):
                if ":" in seg:
                    k, v = seg.split(":")
                    target_counts[k.strip().lower()] = int(v.strip())
        except Exception:
            print(f"⚠️ 解析 target_counts 失败: {raw_target_counts}，将忽略该参数")
            target_counts = {}

    # 显示 qwen-vl-utils 使用状态
    print("\n" + "="*60)
    if QWEN_VL_UTILS_AVAILABLE:
        print("✅ qwen-vl-utils 状态: 已启用")
        print("   数据集将使用 process_vision_info 处理视觉信息")
    else:
        print("⚠️  qwen-vl-utils 状态: 未安装（使用备用方法）")
        print("   数据集将使用手动方法加载图像")
    print("="*60 + "\n")

    initial_stage = "spatial-details" if args.training_stage == "curriculum" else args.training_stage
    train_dataset = Mixed3ClassDataset(
        processor=processor,
        train_files=train_files if train_files and len(train_files) > 0 else None,
        img1_img2_files=img1_img2_files if not (train_files and len(train_files) > 0) else [],
        equal_files=equal_files if not (train_files and len(train_files) > 0) else [],
        base_dir=args.base_dir,
        max_samples=args.max_samples,
        training_stage=initial_stage,
        balance_classes=getattr(args, "balance_classes", True),
        max_samples_per_class=getattr(args, "max_samples_per_class", 1000),
        target_counts=target_counts if args.training_stage == "closer" else {},
        upsample_if_needed=True,
    )

    # 创建验证数据集 - 验证集文件包含三类数据
    validation_files = getattr(args, "validation_files", [])
    if not validation_files:
        if getattr(args, "allow_train_as_val", False):
            print("⚠️  未提供 validation_files，按 allow_train_as_val=True 使用训练数据作为验证集（存在泄露风险）")
            if train_files and len(train_files) > 0:
                validation_files = train_files
            else:
                validation_files = img1_img2_files + equal_files
        else:
            raise ValueError("未提供 validation_files，且未显式启用 --allow_train_as_val。为避免验证集泄露，请提供独立验证集文件。")

    eval_dataset = Mixed3ClassDataset(
        processor=processor,
        train_files=validation_files,  # 使用混合数据文件（包含三类数据）
        img1_img2_files=[],  # 不使用分开的文件
        equal_files=[],  # 不使用分开的文件
        base_dir=args.base_dir,
        max_samples=None,  # 验证集使用所有数据
        training_stage=args.training_stage,
        balance_classes=False,  # 验证集不进行数据平衡
        max_samples_per_class=0,  # 验证集不限制样本数
    )

    # 创建数据整理器 (修正后)
    data_collator_for_seq2seq = DataCollatorForSeq2Seq(
        tokenizer=processor.tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8,
        return_tensors="pt"
    )
    safe_data_collator = SafeDataCollator(data_collator_for_seq2seq)

    # [新增] 根据训练阶段选择学习率
    lr_stage_key = initial_stage if args.training_stage == "curriculum" else args.training_stage
    stage_learning_rate = STAGE_LEARNING_RATES.get(lr_stage_key, args.learning_rate)
    print(f"🎯 训练阶段: {args.training_stage}")
    print(f"📊 使用学习率: {stage_learning_rate}")

    # 依据硬件能力动态选择精度
    bf16_available = is_bf16_supported()
    if bf16_available:
        print("✅ 检测到GPU支持bf16，将启用bf16训练")
    else:
        if torch.cuda.is_available():
            print("⚠️ 当前GPU环境不支持bf16，自动回退到float32训练")
        else:
            print("⚠️ 当前运行在CPU环境，使用float32训练")
    # 创建训练参数 - 针对小数据集和长句子学习优化
    training_args = TrainingArguments(
        output_dir=args.output_dir,
            per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.epochs,
            learning_rate=stage_learning_rate,  # [修改] 使用分阶段学习率
            weight_decay=args.weight_decay,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        eval_strategy="steps",
        save_strategy="steps",
        # Curriculum 场景下各阶段loss不可比，禁用最优模型回滚
        load_best_model_at_end=False,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=False,               # 1. 禁用fp16
        bf16=bf16_available,      # 2. 仅在支持时启用bf16
            max_grad_norm=args.max_grad_norm,
        save_total_limit=5,  # [修复] 增加到5个，避免最佳checkpoint被删除导致训练中断
        # logging_dir=os.path.join(args.output_dir, "tensorboard_logs"),  # 移除不支持的参数
        report_to=["tensorboard"],
            dataloader_num_workers=0,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            optim="adamw_torch", # 4. 使用标准AdamW优化器（更稳定，避免bitsandbytes的CUDA错误）
            remove_unused_columns=False,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",  # 使用平滑的余弦调度器，更稳定
            dataloader_drop_last=False,
        # [显存优化] 针对显存优化的特殊设置
        ignore_data_skip=True,  # 忽略数据跳过，确保完整训练
        prediction_loss_only=False,  # 计算完整的损失
        gradient_checkpointing=True, # 3. 重新启用梯度检查点以节省显存
        dataloader_pin_memory=False,  # [显存优化] 禁用pin_memory减少显存占用
    )

    # Curriculum: 单循环多阶段时，动态切换dataset阶段
    curriculum_callback = None
    if args.training_stage == "curriculum":
        train_dataset.set_epoch(0)
        curriculum_callback = CurriculumCallback(train_dataset)

    # 创建损失曲线监控回调
    loss_curve_callback = LossCurveCallback(
        output_dir=os.path.join(args.output_dir, "loss_curves"),
        save_every_n_steps=25,  # 每25步保存一次损失曲线
        log_every_n_steps=5,    # 每5步记录一次loss到控制台
        use_tensorboard=True  # 启用TensorBoard
    )

    # 创建spatial details监控回调（暂时禁用，避免trainer实例获取问题）
    # spatial_monitor_callback = SpatialDetailsMonitorCallback(
    #     processor=processor,
    #     output_dir=os.path.join(args.output_dir, "spatial_monitoring"),
    #     monitor_every_n_steps=25  # 每25步监控一次spatial details
    #     )

    # 创建轮次checkpoint回调
    epoch_checkpoint_callback = EpochCheckpointCallback(
        save_epochs=args.save_epochs,
        output_dir=args.output_dir
    )

    # 实例化过拟合检测回调（带阶段锁，只在 weighted-cot 生效）
    overfitting_callback = OverfittingCallback(train_dataset=train_dataset)

    # [修复] 根据训练阶段选择Trainer类
    # 在 full-cot 或 weighted-cot 阶段启用 WeightedFocusTrainer，让模型更关注结论部分
    # 其他阶段使用 SafeTrainer（移除自定义参数的基础 Trainer）
    if args.training_stage in ["full-cot", "weighted-cot", "reason-closer", "closer"]:
        print("⚖️  启用 WeightedFocusTrainer (加权Loss，更关注结论部分)")
        trainer_cls = WeightedFocusTrainer
    else:
        print("⚖️  使用标准 Loss 模式 (SafeTrainer)")
        trainer_cls = SafeTrainer

    # 创建训练器
    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=safe_data_collator,
        callbacks=[
            GradientNaNCallback(),
            overfitting_callback,
            loss_curve_callback,
            epoch_checkpoint_callback,
        ] + ([curriculum_callback] if curriculum_callback else []),
    )
    # 避免deprecated警告：使用processing_class而不是tokenizer属性
    try:
        trainer.processing_class = processor
    except Exception:
        pass

    # 开始训练
    print(f"开始 {args.training_stage} 阶段训练...")
    if resume_from_checkpoint:
        print(f"🔄 从checkpoint恢复训练: {resume_from_checkpoint}")
        # 关键修复：trainer.train(resume_from_checkpoint=...)会重新加载模型，可能覆盖我们手动加载的LoRA
        # 解决方案：在trainer创建后、train之前，再次强制加载checkpoint的权重
        # 然后使用resume_from_checkpoint恢复训练状态（optimizer、scheduler等）
        if os.path.exists(os.path.join(resume_from_checkpoint, "adapter_model.safetensors")):
            print(f"🔧 在train之前，强制重新加载checkpoint的LoRA权重...")
            from peft import PeftModel
            if hasattr(model, 'peft_config'):
                device = next(model.parameters()).device
                # 获取基础模型
                base_model = model.get_base_model()
                # 重新加载checkpoint的adapter（确保权重正确）
                model = PeftModel.from_pretrained(base_model, resume_from_checkpoint, is_trainable=True)
                model = model.to(device)
                # 更新trainer的model引用
                trainer.model = model
                # 确保所有LoRA参数都是可训练的
                for name, param in model.named_parameters():
                    if 'lora_' in name:
                        param.requires_grad = True
                # [修复] 确保输入梯度开启（针对 gradient checkpointing）
                if hasattr(model, 'enable_input_require_grads'):
                    model.enable_input_require_grads()
                print(f"✅ 已强制重新加载checkpoint的LoRA权重到trainer")
                # 验证权重：检查一个LoRA参数
                try:
                    for name, param in model.named_parameters():
                        if 'lora_A' in name:
                            print(f"📊 验证权重：{name} mean={param.data.mean().item():.6f}, std={param.data.std().item():.6f}")
                            break
                except:
                    pass
            else:
                print(f"⚠️ 模型不是PeftModel，跳过重新加载")
    print(f"📊 TensorBoard监控已启用，日志将保存到: {os.path.join(args.output_dir, 'loss_curves', 'tensorboard')}")

    # 开始训练（trainer会恢复optimizer、scheduler等状态，但模型权重我们已经手动加载了）
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # 3. 保存当前阶段的LoRA适配器（关键修复点）
    print(f"💾 保存 {args.training_stage} 阶段的LoRA适配器到: {args.output_dir}")
    trainer.save_model(args.output_dir)

    # 4. 不再保存完整模型，只保存LoRA适配器（节省磁盘空间）
    # 推理时可以使用基础模型 + LoRA权重，无需完整模型
    print(f"📝 {args.training_stage} 阶段：已保存LoRA适配器（不保存完整模型以节省空间）")
    print(f"💡 推理时使用：基础模型 + LoRA权重，无需完整模型")

    # 关闭TensorBoard writer
    loss_curve_callback.close()

    print(f"✅ {args.training_stage} 阶段训练完成！")
    print(f"📁 LoRA适配器保存在: {args.output_dir}")

    # 🔧 修复：训练完成后温和清理显存（只清理当前进程，不影响其他训练任务）
    if torch.cuda.is_available():
        del model
        del trainer
        import gc
        gc.collect()
        # 只清理当前进程的未使用缓存，不会影响其他进程正在使用的显存
        torch.cuda.empty_cache()
        # 不调用 synchronize()，避免阻塞其他进程
        current_memory = torch.cuda.memory_allocated(0) / 1024**3
        print(f"🧹 训练完成，当前进程显存已清理（占用: {current_memory:.2f} GB）")

    # 打印TensorBoard使用说明
    tensorboard_dir = os.path.join(args.output_dir, "loss_curves", "tensorboard")
    if os.path.exists(tensorboard_dir):
        print(f"\n📊 TensorBoard日志已保存到: {tensorboard_dir}")
        print(f"启动TensorBoard命令: tensorboard --logdir={tensorboard_dir}")
        print(f"然后在浏览器中打开: http://localhost:6006")


def main():
    """主函数 - 修复LoRA连续训练逻辑"""
    parser = argparse.ArgumentParser(description="Full Fine-tune Qwen2.5-VL on CoT JSON")
    parser.add_argument("--train_files", nargs="+", default=DEFAULT_CONFIG.get("train_files", []),
                       help="混合训练数据文件（包含三类：img1/img2/equal），优先使用")
    parser.add_argument("--img1_img2_files", nargs="+", default=DEFAULT_CONFIG.get("img1_img2_files", []),
                       help="img1/img2数据文件（兼容旧配置，已废弃）")
    parser.add_argument("--equal_files", nargs="+", default=DEFAULT_CONFIG.get("equal_files", []),
                       help="equal数据文件（兼容旧配置，已废弃）")
    # 🔧 修复：使用字符串解析来正确处理布尔值
    def str_to_bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')

    parser.add_argument("--balance_classes", type=str_to_bool, default=False, help="Enable/disable class balancing (true/false)")
    parser.add_argument("--no_balance_classes", action="store_true", help="Disable class balancing (alternative to --balance_classes false)")
    parser.add_argument("--max_samples_per_class", type=int, default=DEFAULT_CONFIG["max_samples_per_class"])
    parser.add_argument("--validation_files", nargs="+", default=DEFAULT_CONFIG["validation_files"], help="Validation files (may contain all three classes)")
    parser.add_argument("--test_files", nargs="+", default=DEFAULT_CONFIG["test_files"], help="Test files")
    parser.add_argument("--base_dir", type=str, default=DEFAULT_CONFIG["base_dir"], help="Base dir to resolve relative image paths (should contain testset)")
    parser.add_argument("--model_path", type=str, default=DEFAULT_CONFIG["model_path"], help="Local model dir")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_CONFIG["output_dir"], help="Output dir")
    parser.add_argument("--training_stage", type=str, default=DEFAULT_CONFIG["training_stage"],
                       choices=["auto", "curriculum", "spatial-details", "full-cot", "weighted-cot", "reason-closer", "closer"],
                       help="Training stage: auto(3阶段顺序跑), curriculum(单循环课程学习), spatial-details, full-cot, weighted-cot 等")
    parser.add_argument("--allow_train_as_val", action="store_true",
                       help="允许在未提供validation_files时用训练集作验证(默认关闭以避免泄露)")
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    parser.add_argument("--batch_size", type=int, default=DEFAULT_CONFIG["batch_size"])
    parser.add_argument("--learning_rate", type=float, default=DEFAULT_CONFIG["learning_rate"])
    parser.add_argument("--max_samples", type=int, default=DEFAULT_CONFIG["max_samples"], help="Limit samples to avoid OOM on CPU")
    parser.add_argument("--max_steps", type=int, default=DEFAULT_CONFIG["max_steps"], help="Maximum training steps")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=DEFAULT_CONFIG["gradient_accumulation_steps"], help="Gradient accumulation steps")
    parser.add_argument("--warmup_ratio", type=float, default=DEFAULT_CONFIG["warmup_ratio"], help="Warmup ratio")
    parser.add_argument("--save_steps", type=int, default=DEFAULT_CONFIG["save_steps"], help="Save checkpoint steps")
    parser.add_argument("--eval_steps", type=int, default=DEFAULT_CONFIG["eval_steps"], help="Evaluation steps")
    parser.add_argument("--logging_steps", type=int, default=DEFAULT_CONFIG["logging_steps"], help="Logging steps")
    parser.add_argument("--max_grad_norm", type=float, default=DEFAULT_CONFIG["max_grad_norm"], help="Max gradient norm")
    parser.add_argument("--weight_decay", type=float, default=DEFAULT_CONFIG["weight_decay"], help="Weight decay")
    parser.add_argument("--save_epochs", nargs="+", type=int, default=DEFAULT_CONFIG["save_epochs"], help="Epochs to save checkpoints")
    parser.add_argument("--from_pretrained", action="store_true", help="Whether to load from a pretrained model")
    parser.add_argument("--accelerate", action="store_true", help="Whether to use accelerate for distributed training")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--target_counts", type=str, default=None, help="Class sampling targets, e.g. 'img1:2000,img2:2000,equal:1200'")
    parser.add_argument("--init_lora_path", type=str, default=None, help="Path to initial LoRA adapter (e.g., stage-1 checkpoint dir)")
    args = parser.parse_args()

    # 修复布尔解析：当传入 --no_balance_classes 时，强制关闭均衡采样
    if getattr(args, "no_balance_classes", False):
        args.balance_classes = False

    # 设置随机种子
    set_seed(args.seed)

    # 使用GPU 0
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    # 额外的内存优化设置
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:512"
    torch.cuda.empty_cache()

    # 输出目录处理
    if "{timestamp}" in args.output_dir:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = args.output_dir.format(timestamp=timestamp)

    print(f"📁 输出目录: {args.output_dir}")

    # Curriculum 单循环课程学习
    if args.training_stage == "curriculum":
        total_epochs = STAGE_EPOCHS.get("spatial-details", 0) + STAGE_EPOCHS.get("full-cot", 0) + STAGE_EPOCHS.get("weighted-cot", 0)
        args.epochs = total_epochs
        print(f"🚀 开始单循环课程学习：总 {total_epochs} epochs (阶段: {STAGE_EPOCHS})")
        args.output_dir = os.path.join(args.output_dir, "curriculum")
        os.makedirs(args.output_dir, exist_ok=True)
        run_single_stage(args, lora_adapter_to_load=None, resume_from_checkpoint=None)
        return

    # 检查是否为自动连续训练
    if args.training_stage == "auto":
        print("🚀 开始自动连续训练：spatial-details → full-cot → weighted-cot")
        run_auto_training(args)
        return
    else:
        # 单阶段训练：自动检测并加载上一阶段的LoRA权重
        print(f"🚀 开始单阶段训练：{args.training_stage}")

        # 自动检测上一阶段的LoRA权重路径
        previous_lora_path = None
        base_output_dir = args.output_dir

        # 设置当前阶段的输出目录
        args.output_dir = os.path.join(base_output_dir, args.training_stage)
        os.makedirs(args.output_dir, exist_ok=True)

        if args.training_stage in ["full-cot", "reason-closer"]:
            # 第二阶段：加载第一阶段的LoRA权重
            previous_lora_path = os.path.join(base_output_dir, "spatial-details")
        elif args.training_stage in ["weighted-cot", "closer"]:
            # 第三阶段：加载第二阶段的LoRA权重
            # 兼容旧命名：如果存在reason-closer目录，优先使用；否则使用full-cot
            reason_closer_path = os.path.join(base_output_dir, "reason-closer")
            full_cot_path = os.path.join(base_output_dir, "full-cot")
            if os.path.exists(reason_closer_path):
                previous_lora_path = reason_closer_path
            else:
                previous_lora_path = full_cot_path

        # 检查上一阶段的LoRA权重是否存在
        # 如果提供了 init_lora_path，则跳过自动检测的警告
        if getattr(args, "init_lora_path", None):
            print(f"🔄 将使用显式指定的初始LoRA: {args.init_lora_path}")
        elif previous_lora_path and os.path.exists(os.path.join(previous_lora_path, "adapter_model.safetensors")):
            print(f"🔄 检测到上一阶段LoRA权重: {previous_lora_path}")
        else:
            print(f"⚠️ 未找到上一阶段LoRA权重，将从零开始训练")

        print(f"📁 输出目录: {args.output_dir}")
        run_single_stage(args, lora_adapter_to_load=previous_lora_path)
        return


if __name__ == "__main__":
    main()
