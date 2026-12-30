#!/usr/bin/env python3
import json
import torch
import sys  # 添加sys导入
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel
import re
import os
_BUNDLE = os.path.dirname(os.path.abspath(__file__))
import argparse
import warnings
import logging
from transformers import logging as hf_logging

# Silence noisy generation warnings and deprecated loader info.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,expandable_segments:True")
hf_logging.set_verbosity_error()
logging.getLogger("transformers.generation_utils").setLevel(logging.ERROR)
logging.getLogger("transformers.generation").setLevel(logging.ERROR)
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
# Ignore specific warning patterns if emitted via the warnings module.
warnings.filterwarnings("ignore", message=r"The following generation flags are not valid")

# Silence transformer generation warnings about ignored flags (temperature/early_stopping).
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

def load_evaluation_data(data_path, samples_per_class=None, classes=None, silent=False):
    """加载测评数据

    Args:
        data_path: 数据文件路径
        samples_per_class: 每个类别采样数量，例如 {'img1': 30, 'img2': 30, 'equal': 30}
        classes: 要加载的类别列表，例如 ['img1', 'img2', 'equal']，如果为None则加载所有类别
    """
    import random
    print(f"📊 正在加载测评数据: {data_path}")
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 按类别分类
    class_samples = {
        'img1': [],
        'img2': [],
        'equal': []
    }

    for item in data:
        if 'target' in item and 'spatial details' in item['target'] and 'closer to completion' in item['target']:
            # 确保target中有reason字段（如果没有则添加空字符串）
            if 'reason' not in item['target']:
                item['target']['reason'] = ''

            # 获取类别
            closer = item['target'].get('closer to completion', '').lower()
            if closer in class_samples:
                class_samples[closer].append(item)

    # 打印原始统计
    print(f"📊 原始数据统计:")
    for cls, samples in class_samples.items():
        print(f"  {cls}: {len(samples)} 个样本")

    # 如果指定了类别，只保留指定类别
    if classes is not None:
        class_samples = {cls: class_samples[cls] for cls in classes if cls in class_samples}
        print(f"📋 筛选类别: {classes}")

    # 如果指定了每个类别的采样数量，进行采样
    valid_samples = []
    if samples_per_class is not None:
        for cls, samples in class_samples.items():
            target_count = samples_per_class.get(cls, len(samples))
            if target_count > 0:
                if len(samples) >= target_count:
                    # 随机采样
                    selected = random.sample(samples, target_count)
                    valid_samples.extend(selected)
                    print(f"  {cls}: 从 {len(samples)} 个样本中采样 {target_count} 个")
                else:
                    # 如果样本不足，使用全部样本
                    valid_samples.extend(samples)
                    print(f"  {cls}: 样本不足，使用全部 {len(samples)} 个样本")
    else:
        # 不限制数量，使用所有样本
        for cls, samples in class_samples.items():
            valid_samples.extend(samples)

    # 打乱顺序
    random.shuffle(valid_samples)

    print(f"✅ 成功加载 {len(valid_samples)} 个有效测评样本")
    return valid_samples

def extract_images_from_messages(messages, base_dir):
    """从消息中提取图片和路径信息"""
    images = []
    image_paths = []

    for message in messages:
        if message['role'] == 'user':
            for content in message['content']:
                if content['type'] == 'image':
                    image_path = content['image']
                    full_path = os.path.join(base_dir, image_path)
                    with Image.open(full_path) as im:
                        images.append(im.convert('RGB'))
                    image_paths.append(image_path)

    return images, image_paths

def create_prompt(messages, processor):
    """创建提示词"""
    # 保留原始消息结构，包括图片标记
    clean_messages = []

    # 添加系统提示词强制英文输出
    clean_messages.append({
        'role': 'system',
        'content': 'You are a helpful assistant. Please answer in English.'
    })

    for message in messages:
        if message['role'] == 'user':
            clean_content = []
            for content in message['content']:
                if content['type'] == 'text':
                    # 直接使用原始文本，确保与测试集/训练集格式完全一致
                    clean_content.append({'type': 'text', 'text': content['text']})
                elif content['type'] == 'image':
                    clean_content.append(content)
            clean_messages.append({'role': 'user', 'content': clean_content})

    # 创建完整的提示词
    prompt = processor.apply_chat_template(clean_messages, tokenize=False, add_generation_prompt=True)

    return prompt

def evaluate_sample(model, processor, sample, base_dir, max_new_tokens=1024):
    """评估单个样本"""
    try:
        # 提取图片和路径信息
        images, image_paths = extract_images_from_messages(sample['messages'], base_dir)
        if len(images) < 2:
            print("⚠️ 样本图片数量不足，跳过")
            return None

        # 创建提示词
        prompt = create_prompt(sample['messages'], processor)

        # 生成回答
        # 使用BatchFeature自带的to方法，确保所有张量（包括嵌套结构）都移动到同一设备
        inputs = processor(text=prompt, images=images, return_tensors="pt")
        try:
            inputs = inputs.to(model.device)
        except AttributeError:
            # 兼容旧版本：退回到逐项移动
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

        # 生成回答
        # 添加停止词，确保模型生成完整的三段式输出（spatial details + reason + closer）
        stop_strings = ["closer to completion:", "closer to completion"]
        stop_token_ids = []
        for stop_str in stop_strings:
            stop_tokens = processor.tokenizer.encode(stop_str, add_special_tokens=False)
            if len(stop_tokens) > 0:
                # 使用停止词序列的最后一个token作为停止条件
                stop_token_ids.append(stop_tokens[-1])

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                do_sample=False,           # 使用贪心，避免冗余与随机性
                num_beams=1,
                max_new_tokens=max_new_tokens,        # 可配置生成长度
                eos_token_id=model.config.eos_token_id,
                # 不设置stop_token_ids，让模型生成完整输出
                # 如果设置了stop_token_ids，可能会在reason部分提前停止
            )

        # 仅解码新生成的文本，避免将提示词混入输出
        try:
            new_token_ids = generated_ids[0][inputs['input_ids'].shape[1]:]
            response = processor.decode(new_token_ids, skip_special_tokens=True).strip()
        except Exception:
            # 兼容回退：使用原有切分方式
            generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            input_end = len(processor.decode(inputs['input_ids'][0], skip_special_tokens=True))
            response = generated_text[input_end:].strip()

        # 提取spatial details
        spatial_details_pred = extract_spatial_details(response)

        # 提取reason
        reason_pred = extract_reason(response)

        # 提取closer to completion
        closer_to_completion_pred = extract_closer_to_completion(response)

        # 生成规范化输出，确保文件中总有标准、单一标签的三段式结果
        def ensure_img_sections(text_block: str) -> str:
            if not text_block:
                return "img1: \nimg2: "
            # 如果已包含 img1/img2 则直接返回；否则包装为两行空占位
            has_img1 = re.search(r'(^|\n)\s*img1\s*:', text_block, flags=re.IGNORECASE) is not None
            has_img2 = re.search(r'(^|\n)\s*img2\s*:', text_block, flags=re.IGNORECASE) is not None
            if has_img1 and has_img2:
                return text_block.strip()
            return f"img1: \nimg2: \n{text_block.strip()}"

        normalized_output = (
            "spatial details:\n"
            f"{ensure_img_sections(spatial_details_pred)}\n"
            f"reason:\n{(reason_pred or '').strip()}\n"
            f"closer to completion: {closer_to_completion_pred or ''}"
        )

        return {
            'predicted_spatial_details': spatial_details_pred,
            'predicted_reason': reason_pred,
            'predicted_closer_to_completion': closer_to_completion_pred,
            'ground_truth_spatial_details': sample['target'].get('spatial details', ''),
            'ground_truth_reason': sample['target'].get('reason', ''),
            'ground_truth_closer_to_completion': sample['target'].get('closer to completion', ''),
            'full_response': response,
            'normalized_output': normalized_output,
            'image_paths': image_paths  # 添加图片路径信息
        }

    except Exception as e:
        raise RuntimeError(f"Evaluation failed on sample {sample.get('sample_id', '?')}") from e

def extract_spatial_details(response):
    """从响应中提取spatial details"""
    # 查找spatial details部分（在reason之前）
    spatial_match = re.search(r'spatial details:\s*(.*?)(?=\nreason:|$)', response, re.DOTALL | re.IGNORECASE)
    if spatial_match:
        spatial_text = spatial_match.group(1).strip()

        # 查找img1和img2的描述
        img1_match = re.search(r'img1:\s*(.*?)(?=\nimg2:|$)', spatial_text, re.DOTALL)
        img2_match = re.search(r'img2:\s*(.*?)(?=\n|$)', spatial_text, re.DOTALL)

        if img1_match and img2_match:
            return f"img1: {img1_match.group(1).strip()}\nimg2: {img2_match.group(1).strip()}"
        else:
            # 如果没有找到img1/img2格式，返回整个spatial details内容
            return spatial_text

    # 如果没有找到spatial details，尝试提取reason之前的内容
    reason_match = re.search(r'reason:', response, re.IGNORECASE)
    if reason_match:
        before_reason = response[:reason_match.start()].strip()
        if before_reason:
            return before_reason

    return ""

def extract_reason(response):
    """从响应中提取reason（修复：正确处理reason为空的情况）"""
    # 查找reason部分（在closer to completion之前）
    # 使用更精确的模式：reason:后面到closer to completion行之间的内容
    # 先尝试匹配reason:后面有换行的情况（更常见）
    reason_match = re.search(r'reason:\s*\n\s*(.*?)(?=\n\s*closer to completion:)', response, re.DOTALL | re.IGNORECASE)
    if reason_match:
        reason_text = reason_match.group(1).strip()
        # 如果reason_text为空或只包含空白，返回空字符串
        if reason_text and len(reason_text) > 0:
            return reason_text

    # 如果没有找到，尝试查找reason:同一行的内容
    reason_match = re.search(r'reason:\s*([^\n]+)(?=\n\s*closer to completion:)', response, re.IGNORECASE)
    if reason_match:
        return reason_match.group(1).strip()

    # 如果没有找到reason:，尝试提取closer to completion之前的内容（如果spatial details之后有内容）
    closer_match = re.search(r'closer to completion:', response, re.IGNORECASE)
    if closer_match:
        # 先检查是否有spatial details
        spatial_match = re.search(r'spatial details:', response, re.IGNORECASE)
        if spatial_match and spatial_match.end() < closer_match.start():
            # 提取spatial details和closer to completion之间的内容
            reason_text = response[spatial_match.end():closer_match.start()].strip()
            # 移除可能的img1/img2描述
            reason_text = re.sub(r'img[12]:\s*.*?(?=\n|$)', '', reason_text, flags=re.DOTALL).strip()
            if reason_text:
                return reason_text

    return ""

def extract_closer_to_completion(response):
    """从响应中提取closer to completion（更稳健：优先取最后一次出现的 closer 标签；兼容换行、Markdown 前缀、冗余文本）"""
    if not response:
        return ""
    text = response.strip()

    # 1) 优先定位最后一次出现的 "closer to completion:" 提示，容忍前缀符号与中文冒号
    try:
        pattern = re.compile(r'closer\s*to\s*completion\s*[:：]\s*', flags=re.IGNORECASE)
        matches = list(pattern.finditer(text))
        if matches:
            last = matches[-1]
            # 从提示末尾向后截取一小段窗口来寻找合法标签（兼容换行）
            window = text[last.end(): last.end() + 200]
            window_low = window.lower()
            # 先直接找标准标签
            tokens = re.findall(r'\b(img1|img2|equal)\b', window_low)
            if tokens:
                return tokens[-1]
            # 兼容 "image 1/2" 文案
            if re.search(r'image\s*1', window_low):
                return 'img1'
            if re.search(r'image\s*2', window_low):
                return 'img2'
            # 兼容“换行后单独一行是标签”的情况
            m_line = re.search(r'^\s*(img1|img2|equal)\b', window_low, flags=re.MULTILINE)
            if m_line:
                return m_line.group(1)
    except Exception:
        pass

    # 2) 兼容 markdown 样式："### closer to completion:\n equal"
    m_md = re.search(r'closer\s*to\s*completion\s*[:：]\s*(?:\r?\n\s*)?(img1|img2|equal)\b',
                     text, flags=re.IGNORECASE)
    if m_md:
        return m_md.group(1).lower()

    # 3) 兜底：从全文取最后一个有效标签
    all_tokens = re.findall(r'\b(img1|img2|equal)\b', text.lower())
    if all_tokens:
        return all_tokens[-1]

    # 4) 再兜底：识别 "image 1/2"
    text_low = text.lower()
    if re.search(r'image\s*1', text_low):
        return 'img1'
    if re.search(r'image\s*2', text_low):
        return 'img2'

    return ""

def calculate_metrics(results):
    """计算评估指标"""
    total_samples = len(results)
    closer_correct = 0
    spatial_details_found = 0
    reason_found = 0

    # 按类别统计
    class_stats = {
        'img1': {'total': 0, 'correct': 0},
        'img2': {'total': 0, 'correct': 0},
        'equal': {'total': 0, 'correct': 0}
    }

    for result in results:
        if result['predicted_closer_to_completion'] and result['ground_truth_closer_to_completion']:
            if result['predicted_closer_to_completion'].lower() == result['ground_truth_closer_to_completion'].lower():
                closer_correct += 1

        # 按类别统计
        gt_class = result.get('ground_truth_closer_to_completion', '').lower()
        if gt_class in class_stats:
            class_stats[gt_class]['total'] += 1
            pred_class = result.get('predicted_closer_to_completion', '').lower()
            if pred_class == gt_class:
                class_stats[gt_class]['correct'] += 1

        if result['predicted_spatial_details']:
            spatial_details_found += 1

        if result['predicted_reason']:
            reason_found += 1

    # 计算每个类别的准确率
    class_accuracy = {}
    for cls, stats in class_stats.items():
        if stats['total'] > 0:
            class_accuracy[cls] = {
                'accuracy': stats['correct'] / stats['total'],
                'correct': stats['correct'],
                'total': stats['total']
            }
        else:
            class_accuracy[cls] = {
                'accuracy': 0.0,
                'correct': 0,
                'total': 0
            }

    metrics = {
        'total_samples': total_samples,
        'closer_to_completion_accuracy': closer_correct / total_samples if total_samples > 0 else 0,
        'spatial_details_coverage': spatial_details_found / total_samples if total_samples > 0 else 0,
        'reason_coverage': reason_found / total_samples if total_samples > 0 else 0,
        'closer_correct_count': closer_correct,
        'spatial_details_found_count': spatial_details_found,
        'reason_found_count': reason_found,
        'class_accuracy': class_accuracy  # 添加按类别的准确率
    }

    return metrics

def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='评估预训练的LoRA模型')
    parser.add_argument('--lora_path', type=str, required=True, help='LoRA模型路径')
    parser.add_argument('--base_model_path', type=str, default=os.path.join(_BUNDLE, "Qwen2.5-VL-7B-Instruct"), help='基础模型路径')
    parser.add_argument('--data_path', type=str, default=os.path.join(_BUNDLE, "test.json"), help='测试数据路径')
    parser.add_argument('--base_dir', type=str, default=_BUNDLE, help='图片基础目录')
    parser.add_argument('--output_path', type=str, default=None, help='输出JSON文件路径（可选，默认自动生成）')
    parser.add_argument('--output_file', type=str, default=None, help='输出文本文件路径（可选，默认自动生成）')
    parser.add_argument('--use_quantization', action='store_true', help='使用4bit量化以节省显存')
    parser.add_argument('--max_samples', type=int, default=None, help='最大评估样本数（默认评估所有样本）')
    parser.add_argument('--samples_per_class', type=str, default=None, help='每个类别的样本数，格式: img1:30,img2:30,equal:30')
    parser.add_argument('--classes', type=str, default=None, help='要评估的类别，用逗号分隔，例如: img1,img2,equal')
    parser.add_argument('--silent', action='store_true', help='静默模式，减少输出')
    parser.add_argument('--max_new_tokens', type=int, default=1024, help='生成最大新token数，默认为1024，确保有足够token生成完整的reason和conclusion')

    args = parser.parse_args()

    # 解析samples_per_class参数
    samples_per_class = None
    if args.samples_per_class:
        samples_per_class = {}
        for item in args.samples_per_class.split(','):
            if ':' in item:
                cls, count = item.split(':')
                samples_per_class[cls.strip()] = int(count.strip())

    # 解析classes参数
    classes = None
    if args.classes:
        classes = [cls.strip() for cls in args.classes.split(',')]

    # 设置数值稳定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 配置路径（显式转为绝对路径，避免为空或相对路径导致HF误判为repo id）
    base_model_path = os.path.abspath(args.base_model_path) if args.base_model_path else os.path.join(_BUNDLE, "Qwen2.5-VL-7B-Instruct")
    lora_path = args.lora_path

    if not os.path.exists(lora_path):
        if not args.silent:
            print(f"❌ 训练好的模型路径不存在: {lora_path}")
        return

    # 检查是否有adapter_model.safetensors或adapter_config.json
    if not os.path.exists(os.path.join(lora_path, "adapter_model.safetensors")) and \
       not os.path.exists(os.path.join(lora_path, "adapter_config.json")):
        if not args.silent:
            print(f"⚠️ 警告: {lora_path} 可能不是有效的LoRA checkpoint（缺少adapter文件）")
        return

    if not args.silent:
        print(f"✅ 使用训练好的模型: {lora_path}")

    data_path = args.data_path
    base_dir = args.base_dir

    # 自动生成输出文件名
    if args.output_path is None:
        # 从lora_path提取checkpoint名称
        checkpoint_name = os.path.basename(lora_path)
        parent_dir = os.path.basename(os.path.dirname(lora_path))
        output_path = f"{parent_dir}_{checkpoint_name}_evaluation_result.json"
    else:
        output_path = args.output_path

    if args.output_file is None:
        checkpoint_name = os.path.basename(lora_path)
        parent_dir = os.path.basename(os.path.dirname(lora_path))
        output_file = f"{parent_dir}_{checkpoint_name}_output.txt"
    else:
        output_file = args.output_file

    # 加载模型和处理器
    print("🔄 正在加载模型...")
    processor = AutoProcessor.from_pretrained(base_model_path, use_fast=False)

    # 统一使用GPU 0 (当CUDA_VISIBLE_DEVICES=1时，实际使用GPU 1)
    device = torch.device("cuda:0")
    print(f"🎯 使用设备: {device}")
    torch.cuda.empty_cache()
    # accelerate 0.30+ 期望 max_memory 的 key 为整数或 "cpu"/"mps"/"disk"
    gpu_index = device.index if device.index is not None else 0
    max_memory = {gpu_index: "22GiB", "cpu": "48GiB"}

    # 使用量化配置以节省显存（如果需要）
    if args.use_quantization:
        print("🔧 使用4bit量化以节省显存...")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,  # 允许CPU offload
        )
        # 允许自动切分到CPU，降低OOM风险
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_model_path,
            quantization_config=quantization_config,
            device_map="auto",
            max_memory=max_memory,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    else:
        # 使用bfloat16以节省显存（RTX 5090兼容）
        # 注意：Qwen2.5 的 from_pretrained 不接受 dtype 位置参数，需使用 torch_dtype
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_model_path,
            torch_dtype=torch.bfloat16,  # 使用bfloat16节省显存
            device_map="auto",
            max_memory=max_memory,
            low_cpu_mem_usage=True,
        )
        print("   ✅ 模型已加载到GPU")

    # 直接在当前设备上加载LoRA适配器，避免CPU/GPU来回迁移导致的设备不一致问题
    print("🔄 加载LoRA适配器...")
    try:
        model = PeftModel.from_pretrained(model, lora_path)
        # 再次显式迁移到目标设备，确保所有权重在同一设备上
        model = model.to(device)
        print("   ✅ LoRA适配器已加载并移到GPU")
    except Exception as e:
        print(f"❌ LoRA加载失败: {e}")
        raise

    model.eval()

    # 清理GPU缓存
    torch.cuda.empty_cache()

    print("🔍 准备加载测评数据...")
    sys.stdout.flush()  # 强制刷新输出

    # 加载测评数据
    samples = load_evaluation_data(data_path, samples_per_class=samples_per_class, classes=classes, silent=args.silent)

    print(f"🔍 Data loaded, total {len(samples)} samples")
    sys.stdout.flush()

    if not samples:
        print("❌ 没有找到有效的测评样本")
        return

    # 限制样本数量
    if args.max_samples and args.max_samples > 0:
        samples = samples[:args.max_samples]
        print(f"📝 Limit evaluation samples to: {len(samples)}")

    # 开始评估
    start_sample_index = 1  # 从第1个样本开始
    print(f"\n🚀 Start evaluating {len(samples)} samples...")
    print(f"📝 Start from sample {start_sample_index} (fresh run)")
    sys.stdout.flush()  # 强制刷新输出
    results = []

    # 创建并初始化输出文件
    print(f"📝 Create output file {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write(f"{os.path.basename(lora_path)} evaluation results\n")
        f.write(f"Model path: {lora_path}\n")
        f.write("=" * 80 + "\n\n")

    for i, sample in enumerate(samples):
        # 从第1个样本开始，不需要跳过

        print(f"\n--- Sample {i+1}/{len(samples)} ---")
        result = evaluate_sample(model, processor, sample, base_dir, max_new_tokens=args.max_new_tokens)
        if result:
            results.append(result)

            # 立即写入当前样本的结果到文件
            with open(output_file, 'a', encoding='utf-8') as f:
                f.write(f"Sample {i+1}:\n")
                f.write("-" * 50 + "\n")
                # image paths
                if 'image_paths' in result and len(result['image_paths']) >= 2:
                    f.write(f"Image paths:\n")
                    f.write(f"  img1: {result['image_paths'][0]}\n")
                    f.write(f"  img2: {result['image_paths'][1]}\n")
                    f.write(f"\n")

                # predicted results
                f.write(f"[Predicted]\n")
                f.write(f"spatial details:\n{result['predicted_spatial_details']}\n\n")
                f.write(f"reason:\n{result['predicted_reason']}\n\n")
                f.write(f"closer to completion: {result['predicted_closer_to_completion']}\n\n")

                # 写入标准化输出（强制三段式、单标签）
                f.write(f"【标准化输出】\n{result.get('normalized_output','')}\n\n")

                # 写入真实标签
                f.write(f"[Ground truth]\n")
                f.write(f"spatial details:\n{result['ground_truth_spatial_details']}\n\n")
                f.write(f"reason:\n{result['ground_truth_reason']}\n\n")
                f.write(f"closer to completion: {result['ground_truth_closer_to_completion']}\n\n")

                # 写入完整输出
                f.write(f"[Full model output]\n{result['full_response']}\n")
                f.write("\n" + "=" * 80 + "\n\n")

            # 打印当前样本的结果
            print(f"预测的closer to completion: {result['predicted_closer_to_completion']}")
            print(f"真实的closer to completion: {result['ground_truth_closer_to_completion']}")
            print(f"spatial details是否生成: {'是' if result['predicted_spatial_details'] else '否'}")
            print(f"reason是否生成: {'是' if result['predicted_reason'] else '否'}")
            print(f"[Full model output preview] {result['full_response'][:300]}...")
            print(f"✅ 样本 {i+1} 已写入文件")

    # 计算指标
    metrics = calculate_metrics(results)

    # 打印结果
    print(f"\n{'='*60}")
    print("📊 评估结果汇总")
    print(f"{'='*60}")
    print(f"总样本数: {metrics['total_samples']}")
    print(f"closer to completion 准确率: {metrics['closer_to_completion_accuracy']:.2%}")
    print(f"spatial details 覆盖率: {metrics['spatial_details_coverage']:.2%}")
    print(f"reason 覆盖率: {metrics['reason_coverage']:.2%}")
    print(f"closer to completion 正确数: {metrics['closer_correct_count']}")
    print(f"spatial details 生成数: {metrics['spatial_details_found_count']}")
    print(f"reason 生成数: {metrics['reason_found_count']}")

    # 打印按类别的准确率
    print(f"\n{'='*60}")
    print("📊 按类别准确率")
    print(f"{'='*60}")
    if 'class_accuracy' in metrics:
        for cls, acc_info in metrics['class_accuracy'].items():
            print(f"{cls}: {acc_info['accuracy']:.2%} ({acc_info['correct']}/{acc_info['total']})")
    else:
        print("⚠️ 未找到按类别的准确率信息")

    # 保存详细结果
    output_data = {
        'metrics': metrics,
        'detailed_results': results
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n💾 详细结果已保存到: {output_path}")
    print(f"📝 所有模型输出已实时保存到: {output_file}")

    # 分析错误案例
    print(f"\n🔍 错误案例分析:")
    error_cases = [r for r in results if r['predicted_closer_to_completion'] != r['ground_truth_closer_to_completion']]
    if error_cases:
        print(f"找到 {len(error_cases)} 个错误案例:")
        for i, case in enumerate(error_cases[:3]):
            print(f"\n错误案例 {i+1}:")
            print(f"预测: {case['predicted_closer_to_completion']}")
            print(f"真实: {case['ground_truth_closer_to_completion']}")
            print(f"响应: {case['full_response'][:200]}...")
    else:
        print("🎉 没有发现错误案例！")

    # 清理模型和显存
    print("\n🧹 清理模型和显存...")
    del model
    del processor
    torch.cuda.empty_cache()
    import gc
    gc.collect()
    print("✅ 清理完成")

if __name__ == "__main__":
    main()
