#!/usr/bin/env python3
"""
IWSLT17 Transformer机器翻译训练脚本
德语-英语翻译任务
"""

import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.append(str(project_root / "src"))

import torch
from src.config import Config
from src.data_processor import create_data_loaders
from src.model import Transformer
from src.trainer import Trainer
from src.utils import set_seed, print_model_info, check_gpu_memory


def main():
    """主函数"""
    print(" IWSLT17 Transformer机器翻译项目")
    print("=" * 60)

    # 初始化配置
    config = Config()

    print(f" 数据目录: {config.DATA_DIR}")
    print(f" 语言对: {config.SOURCE_LANG} → {config.TARGET_LANG}")
    print(f" 设备: {config.DEVICE}")
    print(f" 批大小: {config.BATCH_SIZE}")
    print(f" 词汇量: {config.VOCAB_SIZE}")
    print(f" 学习率: {config.LEARNING_RATE}")
    print("=" * 60)

    # 设置随机种子
    set_seed(config.SEED)

    # 检查GPU
    check_gpu_memory()

    try:
        # 1. 准备数据
        print("\n 准备数据...")
        train_loader, dev_loader, processor = create_data_loaders(config)

        # 2. 创建模型
        print("\n 创建模型...")
        model = Transformer(
            vocab_size=processor.tokenizer.vocab_size(),
            d_model=config.D_MODEL,
            n_heads=config.N_HEADS,
            n_layers=config.N_LAYERS,
            d_ff=config.D_FF,
            max_seq_len=config.MAX_SEQ_LEN,
            dropout=config.DROPOUT
        ).to(config.DEVICE)

        # 打印模型信息
        print_model_info(model, config)

        # 3. 创建训练器
        print("\n 创建训练器...")
        trainer = Trainer(model, train_loader, dev_loader, processor, config)

        # 4. 开始训练
        print("\n 开始训练...")
        trainer.train()

        print("\n 训练完成!")

    except KeyboardInterrupt:
        print("\n 训练被用户中断")
    except FileNotFoundError as e:
        print(f"\n 文件未找到: {e}")
        print("请确保数据文件放在正确位置:")
        print(f"   {config.DATA_DIR}")
    except Exception as e:
        print(f"\n 发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
