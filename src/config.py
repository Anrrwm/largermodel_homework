import torch
import os
from pathlib import Path


class Config:
    """优化后的项目配置"""

    # 项目路径
    PROJECT_ROOT = Path(__file__).parent.parent
    DATA_DIR = PROJECT_ROOT / "data" / "DeEnItNlRo-DeEnItNlRo"
    CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
    LOG_DIR = PROJECT_ROOT / "logs"

    # 创建必要目录
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)

    #  语言对选择
    SOURCE_LANG = "de"  # 德语
    TARGET_LANG = "en"  # 英语
    LANGUAGE_PAIR = f"{SOURCE_LANG}-{TARGET_LANG}"

    # 调整后的模型参数 - 减小模型防止过拟合
    D_MODEL = 256  # 减小模型维度
    N_HEADS = 8  # 注意力头数
    N_LAYERS = 5  # 减少层数
    D_FF = 1024  # 减小前馈网络维度
    MAX_SEQ_LEN = 100  # 序列长度
    VOCAB_SIZE = 32000  # 减小词汇量
    DROPOUT = 0.1  # 增加Dropout防止过拟合

    #  优化后的训练参数
    BATCH_SIZE = 32  # 减小批大小
    LEARNING_RATE = 2e-4  # 降低学习率
    NUM_EPOCHS = 100  # 训练轮数
    WARMUP_STEPS = 1000  # 预热步数
    GRADIENT_CLIP = 0.5  # 更严格的梯度裁剪
    LABEL_SMOOTHING = 0.05  # 减少标签平滑

    # 训练监控
    EVAL_EVERY = 2000  # 评估频率
    SAVE_EVERY = 5000  # 保存频率
    LOG_EVERY = 100  # 日志频率

    #  早停参数
    EARLY_STOP_PATIENCE = 10  # 增加早停耐心值
    MIN_DELTA = 0.05  # 最小改进阈值

    #  设备配置
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 0  # 设为0避免多进程问题

    #  实验设置
    MAX_TRAIN_SAMPLES = 240000  # 训练样本数
    MAX_DEV_SAMPLES = 4000  # 开发样本数
    SEED = 42  # 随机种子

    #  解码参数
    BEAM_SIZE = 3  # 减小beam size
    MAX_DECODE_LENGTH = 80  # 最大解码长度
    LENGTH_PENALTY = 0.8  # 长度惩罚

    @classmethod
    def get_file_paths(cls):
        """获取数据文件路径"""
        return {
            'train_src': cls.DATA_DIR / f"train.tags.{cls.LANGUAGE_PAIR}.{cls.SOURCE_LANG}",
            'train_tgt': cls.DATA_DIR / f"train.tags.{cls.LANGUAGE_PAIR}.{cls.TARGET_LANG}",
            'dev_src': cls.DATA_DIR / f"IWSLT17.TED.dev2010.{cls.LANGUAGE_PAIR}.{cls.SOURCE_LANG}.xml",
            'dev_tgt': cls.DATA_DIR / f"IWSLT17.TED.dev2010.{cls.LANGUAGE_PAIR}.{cls.TARGET_LANG}.xml"
        }
