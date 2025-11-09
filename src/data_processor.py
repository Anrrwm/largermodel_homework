import re
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Tuple, Dict
import sentencepiece as spm
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


class DataProcessor:
    """修复版数据处理器 - 重点解决数据对齐问题"""

    def __init__(self, config):
        self.config = config
        self.tokenizer = None
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3

    def clean_text(self, text: str) -> str:
        """改进的文本清理 - 更保守的清理策略"""
        if not text:
            return ""

        # 移除XML标签
        text = re.sub(r'<[^>]+>', '', text)
        # 移除多余空格
        text = re.sub(r'\s+', ' ', text).strip()
        # 只移除明显的噪声字符，保留更多内容
        text = re.sub(r'[^\w\s\.\?\!\,\;\:\-\'\"\(\)\[\]\/]', '', text)

        return text

    def is_valid_pair(self, src: str, tgt: str) -> bool:
        """更宽松的质量过滤 - 保留更多数据"""
        if not src or not tgt:
            return False

        src_words = src.split()
        tgt_words = tgt.split()

        # 基本长度检查 - 更宽松
        if not (1 <= len(src_words) <= 80 and 1 <= len(tgt_words) <= 80):
            return False

        # 长度比例检查 - 更宽松
        if len(tgt_words) == 0:
            return False
        length_ratio = len(src_words) / len(tgt_words)
        if not (0.1 <= length_ratio <= 10.0):
            return False

        return True

    def load_train_data(self) -> List[Tuple[str, str]]:
        """改进的训练数据加载 - 确保句子对齐"""
        print(" 加载训练数据...")

        file_paths = self.config.get_file_paths()
        src_file = file_paths['train_src']
        tgt_file = file_paths['train_tgt']

        if not src_file.exists() or not tgt_file.exists():
            raise FileNotFoundError(f"训练文件不存在: {src_file} 或 {tgt_file}")

        data_pairs = []

        print(f" 读取源文件: {src_file}")
        print(f" 读取目标文件: {tgt_file}")

        with open(src_file, 'r', encoding='utf-8', errors='ignore') as f_src, \
                open(tgt_file, 'r', encoding='utf-8', errors='ignore') as f_tgt:

            src_lines = f_src.readlines()
            tgt_lines = f_tgt.readlines()

            print(f" 源语言行数: {len(src_lines)}")
            print(f" 目标语言行数: {len(tgt_lines)}")

            # 确保行数匹配
            total_lines = min(len(src_lines), len(tgt_lines))

            for i in tqdm(range(total_lines), desc="处理训练数据"):
                src_clean = self.clean_text(src_lines[i])
                tgt_clean = self.clean_text(tgt_lines[i])

                # 使用更宽松的过滤
                if self.is_valid_pair(src_clean, tgt_clean):
                    data_pairs.append((src_clean, tgt_clean))

                # 限制数据量
                if len(data_pairs) >= self.config.MAX_TRAIN_SAMPLES:
                    break

        # 打乱数据
        random.shuffle(data_pairs)
        print(f" 训练数据加载完成: {len(data_pairs)} 对")

        # 显示数据样例
        if data_pairs:
            print("\n 数据样例:")
            for i in range(min(3, len(data_pairs))):
                print(f"  源语言: {data_pairs[i][0][:100]}...")
                print(f"  目标语言: {data_pairs[i][1][:100]}...")
                print()

        return data_pairs

    def load_dev_data(self) -> List[Tuple[str, str]]:
        """修复的开发数据加载 - 正确解析XML对齐"""
        print(" 加载开发数据...")

        file_paths = self.config.get_file_paths()
        src_file = file_paths['dev_src']
        tgt_file = file_paths['dev_tgt']

        data_pairs = []

        if src_file.exists() and tgt_file.exists():
            try:
                # 使用改进的XML解析
                src_sentences = self._extract_sentences_from_xml(src_file)
                tgt_sentences = self._extract_sentences_from_xml(tgt_file)

                print(f" 源语言句子: {len(src_sentences)}")
                print(f" 目标语言句子: {len(tgt_sentences)}")

                # 确保句子数量匹配
                min_len = min(len(src_sentences), len(tgt_sentences))

                for i in range(min_len):
                    src = src_sentences[i]
                    tgt = tgt_sentences[i]
                    if self.is_valid_pair(src, tgt):
                        data_pairs.append((src, tgt))

                    if len(data_pairs) >= self.config.MAX_DEV_SAMPLES:
                        break

            except Exception as e:
                print(f" XML解析失败: {e}")
                print(" 使用训练数据的子集作为开发集...")
                # 备用：从训练数据中分割开发集
                train_data = self.load_train_data()
                if train_data:
                    dev_size = min(self.config.MAX_DEV_SAMPLES, len(train_data) // 10)
                    data_pairs = train_data[-dev_size:]
        else:
            print(" 开发集文件不存在，从训练集创建...")
            train_data = self.load_train_data()
            if train_data:
                dev_size = min(self.config.MAX_DEV_SAMPLES, len(train_data) // 10)
                data_pairs = train_data[-dev_size:]

        print(f" 开发数据加载完成: {len(data_pairs)} 对")

        # 显示开发集样例
        if data_pairs:
            print("\n 开发集样例:")
            for i in range(min(2, len(data_pairs))):
                print(f"  源语言: {data_pairs[i][0][:80]}...")
                print(f"  目标语言: {data_pairs[i][1][:80]}...")
                print()

        return data_pairs

    def _extract_sentences_from_xml(self, xml_file: Path) -> List[str]:
        """改进的XML句子提取 - 保持句子顺序"""
        sentences = []
        try:
            print(f" 解析XML: {xml_file}")

            with open(xml_file, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

            # 按文档顺序提取句子
            doc_pattern = r'<doc[^>]*>(.*?)</doc>'
            docs = re.findall(doc_pattern, content, re.DOTALL)

            for doc_content in docs:
                # 提取段落
                seg_pattern = r'<seg[^>]*>([^<]+)</seg>'
                segments = re.findall(seg_pattern, doc_content)

                for segment in segments:
                    clean_sent = self.clean_text(segment)
                    if clean_sent and len(clean_sent.split()) >= 1:
                        sentences.append(clean_sent)

            print(f" 提取到 {len(sentences)} 个句子")

        except Exception as e:
            print(f" XML解析错误: {e}")
            # 简单的正则表达式备用方案
            try:
                with open(xml_file, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                pattern = r'<seg[^>]*>([^<]+)</seg>'
                matches = re.findall(pattern, content)
                for match in matches:
                    clean_sent = self.clean_text(match)
                    if clean_sent:
                        sentences.append(clean_sent)
            except:
                pass

        return sentences

    def train_tokenizer(self, train_data: List[Tuple[str, str]]):
        """优化的tokenizer训练"""
        print("训练tokenizer...")

        if not train_data:
            raise ValueError("训练数据为空")

        # 收集所有文本
        all_texts = []
        for src, tgt in train_data:
            if src and tgt:  # 确保文本非空
                all_texts.extend([src, tgt])

        print(f" 收集到 {len(all_texts)} 条文本")

        if len(all_texts) < 1000:
            print(" 文本数量过少，可能影响tokenizer质量")

        # 写入临时文件
        temp_file = self.config.PROJECT_ROOT / "temp_corpus.txt"
        with open(temp_file, 'w', encoding='utf-8') as f:
            for text in all_texts:
                f.write(text + '\n')

        # 简化的tokenizer训练参数
        model_prefix = str(self.config.CHECKPOINT_DIR / "tokenizer")

        try:
            spm.SentencePieceTrainer.train(
                input=str(temp_file),
                model_prefix=model_prefix,
                vocab_size=self.config.VOCAB_SIZE,
                model_type='bpe',
                pad_id=self.pad_id,
                unk_id=self.unk_id,
                bos_id=self.bos_id,
                eos_id=self.eos_id,
                pad_piece='<pad>',
                unk_piece='<unk>',
                bos_piece='<s>',
                eos_piece='</s>',
                character_coverage=0.995,
                max_sentence_length=2048
            )

            # 加载tokenizer
            self.tokenizer = spm.SentencePieceProcessor()
            self.tokenizer.load(f"{model_prefix}.model")

            print(f" Tokenizer训练完成: 词汇量 {self.tokenizer.vocab_size()}")

        except Exception as e:
            print(f" Tokenizer训练失败: {e}")
            raise
        finally:
            # 清理临时文件
            if temp_file.exists():
                temp_file.unlink()

    def load_tokenizer(self):
        """加载已训练的tokenizer"""
        model_path = str(self.config.CHECKPOINT_DIR / "tokenizer.model")
        if Path(model_path).exists():
            try:
                self.tokenizer = smp.SentencePieceProcessor()
                self.tokenizer.load(model_path)
                print(f" 加载已有tokenizer: 词汇量 {self.tokenizer.vocab_size()}")
                return True
            except Exception as e:
                print(f" 加载tokenizer失败: {e}")
                return False
        return False

    def encode(self, text: str) -> List[int]:
        """编码文本"""
        if self.tokenizer is None:
            raise ValueError("Tokenizer未初始化")
        if not text:
            return []
        return self.tokenizer.encode(text, out_type=int)

    def decode(self, ids: List[int]) -> str:
        """解码文本"""
        if self.tokenizer is None:
            raise ValueError("Tokenizer未初始化")
        if not ids:
            return ""
        # 过滤特殊token
        filtered_ids = [id for id in ids if id not in [self.pad_id, self.bos_id, self.eos_id]]
        return self.tokenizer.decode(filtered_ids)


class TranslationDataset(Dataset):
    """翻译数据集"""

    def __init__(self, data_pairs: List[Tuple[str, str]], processor: DataProcessor, config):
        self.data_pairs = data_pairs
        self.processor = processor
        self.config = config

    def __len__(self):
        return len(self.data_pairs)

    def __getitem__(self, idx):
        src_text, tgt_text = self.data_pairs[idx]

        # 编码
        try:
            src_ids = [self.processor.bos_id] + self.processor.encode(src_text) + [self.processor.eos_id]
            tgt_ids = [self.processor.bos_id] + self.processor.encode(tgt_text) + [self.processor.eos_id]
        except Exception:
            # 出错时返回最小有效序列
            src_ids = [self.processor.bos_id, self.processor.eos_id]
            tgt_ids = [self.processor.bos_id, self.processor.eos_id]

        # 截断
        if len(src_ids) > self.config.MAX_SEQ_LEN:
            src_ids = src_ids[:self.config.MAX_SEQ_LEN - 1] + [self.processor.eos_id]
        if len(tgt_ids) > self.config.MAX_SEQ_LEN:
            tgt_ids = tgt_ids[:self.config.MAX_SEQ_LEN - 1] + [self.processor.eos_id]

        return {
            'src_ids': torch.tensor(src_ids, dtype=torch.long),
            'tgt_ids': torch.tensor(tgt_ids, dtype=torch.long),
            'src_text': src_text,
            'tgt_text': tgt_text
        }


def collate_fn(batch):
    """批处理函数"""
    src_ids = [item['src_ids'] for item in batch]
    tgt_ids = [item['tgt_ids'] for item in batch]

    # 获取最大长度
    src_max_len = max(len(ids) for ids in src_ids)
    tgt_max_len = max(len(ids) for ids in tgt_ids)

    # 填充
    src_padded = []
    tgt_padded = []
    src_masks = []
    tgt_masks = []

    for src, tgt in zip(src_ids, tgt_ids):
        # 源序列填充
        src_pad_len = src_max_len - len(src)
        src_padded.append(torch.cat([src, torch.zeros(src_pad_len, dtype=torch.long)]))
        src_masks.append(torch.cat([torch.ones(len(src)), torch.zeros(src_pad_len)]).bool())

        # 目标序列填充
        tgt_pad_len = tgt_max_len - len(tgt)
        tgt_padded.append(torch.cat([tgt, torch.zeros(tgt_pad_len, dtype=torch.long)]))
        tgt_masks.append(torch.cat([torch.ones(len(tgt)), torch.zeros(tgt_pad_len)]).bool())

    return {
        'src_ids': torch.stack(src_padded),
        'tgt_ids': torch.stack(tgt_padded),
        'src_mask': torch.stack(src_masks),
        'tgt_mask': torch.stack(tgt_masks),
        'src_texts': [item['src_text'] for item in batch],
        'tgt_texts': [item['tgt_text'] for item in batch]
    }


def create_data_loaders(config):
    """创建数据加载器"""
    print(" 初始化数据处理器...")

    # 初始化数据处理器
    processor = DataProcessor(config)

    # 加载或训练tokenizer
    print(" 检查tokenizer...")
    if not processor.load_tokenizer():
        print(" 训练新tokenizer...")
        train_data = processor.load_train_data()
        if not train_data:
            raise ValueError("训练数据为空，无法训练tokenizer")
        processor.train_tokenizer(train_data)
    else:
        print(" 加载训练数据...")
        train_data = processor.load_train_data()

    # 加载开发数据
    print(" 加载开发数据...")
    dev_data = processor.load_dev_data()

    if not train_data:
        raise ValueError(" 训练数据为空!")
    if not dev_data:
        print(" 开发数据为空，使用训练数据的一部分")
        dev_data = train_data[-1000:]  # 使用最后1000个样本作为开发集
        train_data = train_data[:-1000]  # 移除这部分数据

    # 创建数据集
    print(" 创建数据集...")
    train_dataset = TranslationDataset(train_data, processor, config)
    dev_dataset = TranslationDataset(dev_data, processor, config)

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=True
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    print(f" 数据加载器创建完成!")
    print(f"   训练集: {len(train_dataset)} 样本, {len(train_loader)} 批次")
    print(f"   开发集: {len(dev_dataset)} 样本, {len(dev_loader)} 批次")

    return train_loader, dev_loader, processor
