import torch
import random
import numpy as np
from pathlib import Path


def set_seed(seed=42):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model):
    """统计模型参数"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'total': total, 'trainable': trainable}


def format_time(seconds):
    """格式化时间"""
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d}"


def print_model_info(model, config):
    """打印模型信息"""
    params = count_parameters(model)
    print("=" * 60)
    print(" 模型架构信息")
    print("=" * 60)
    print(f" 总参数数量: {params['total']:,}")
    print(f" 可训练参数: {params['trainable']:,}")
    print(f" 模型维度: {config.D_MODEL}")
    print(f" 注意力头数: {config.N_HEADS}")
    print(f" 层数: {config.N_LAYERS}")
    print(f" 前馈维度: {config.D_FF}")
    print(f" 词汇量: {config.VOCAB_SIZE}")
    print(f" 最大序列长度: {config.MAX_SEQ_LEN}")
    print("=" * 60)


def check_gpu_memory():
    """检查GPU内存"""
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(0).total_memory
        allocated_memory = torch.cuda.memory_allocated(0)
        free_memory = total_memory - allocated_memory

        print(f" GPU信息:")
        print(f"   总内存: {total_memory / 1024 ** 3:.1f} GB")
        print(f"   已使用: {allocated_memory / 1024 ** 3:.1f} GB")
        print(f"   可用: {free_memory / 1024 ** 3:.1f} GB")
    else:
        print(" GPU不可用，使用CPU训练")
