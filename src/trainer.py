import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import math
import time
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from collections import deque


class LabelSmoothingLoss(nn.Module):
    """标签平滑损失"""

    def __init__(self, vocab_size, smoothing=0.1, ignore_index=0):
        super().__init__()
        self.vocab_size = vocab_size
        self.smoothing = smoothing
        self.ignore_index = ignore_index

    def forward(self, pred, target):
        batch_size, seq_len = target.shape
        pred = pred.reshape(-1, self.vocab_size)
        target = target.reshape(-1)

        # 创建mask
        mask = (target != self.ignore_index).float()

        # 计算损失
        log_pred = torch.log_softmax(pred, dim=1)
        nll_loss = -log_pred.gather(1, target.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_pred.mean(dim=1)

        loss = (1 - self.smoothing) * nll_loss + self.smoothing * smooth_loss
        loss = (loss * mask).sum() / (mask.sum() + 1e-8)

        return loss


class EarlyStopping:
    """修复的早停机制 - 支持损失监控（越小越好）"""

    def __init__(self, patience=7, min_delta=0.01, monitor='loss'):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor  # 'loss' 或 'score'
        self.best_value = None
        self.counter = 0
        self.early_stop = False
        self.best_epoch = 0

    def __call__(self, current_value, epoch=None):
        """
        Args:
            current_value: 当前监控值
            epoch: 当前epoch（可选）
        """
        if epoch is not None:
            current_epoch = epoch
        else:
            current_epoch = self.counter

        if self.best_value is None:
            self.best_value = current_value
            self.best_epoch = current_epoch
            self.counter = 0
        else:
            if self.monitor == 'loss':
                # 监控损失：越小越好
                if current_value < self.best_value - self.min_delta:
                    # 损失有显著改善
                    self.best_value = current_value
                    self.best_epoch = current_epoch
                    self.counter = 0
                    print(f"📉 损失改善: {current_value:.4f} (最佳: {self.best_value:.4f})")
                else:
                    # 损失没有显著改善
                    self.counter += 1
                    print(
                        f" 早停计数: {self.counter}/{self.patience} (当前: {current_value:.4f}, 最佳: {self.best_value:.4f})")

                    if self.counter >= self.patience:
                        self.early_stop = True
                        print(f" 早停触发! 已等待 {self.patience} 轮无改善")

            elif self.monitor == 'score':
                # 监控分数：越大越好
                if current_value > self.best_value + self.min_delta:
                    # 分数有显著改善
                    self.best_value = current_value
                    self.best_epoch = current_epoch
                    self.counter = 0
                    print(f" 分数改善: {current_value:.4f} (最佳: {self.best_value:.4f})")
                else:
                    # 分数没有显著改善
                    self.counter += 1
                    print(
                        f"⏰ 早停计数: {self.counter}/{self.patience} (当前: {current_value:.4f}, 最佳: {self.best_value:.4f})")

                    if self.counter >= self.patience:
                        self.early_stop = True
                        print(f" 早停触发! 已等待 {self.patience} 轮无改善")

    def reset(self):
        """重置早停状态"""
        self.best_value = None
        self.counter = 0
        self.early_stop = False
        self.best_epoch = 0


class SimpleDecoder:
    """简化的贪心解码器"""

    def __init__(self, model, processor, max_length=50):
        self.model = model
        self.processor = processor
        self.max_length = max_length

    def decode(self, src, src_mask, num_samples=None):
        """简单贪心解码"""
        batch_size = src.size(0)
        if num_samples:
            batch_size = min(batch_size, num_samples)
            src = src[:batch_size]
            src_mask = src_mask[:batch_size] if src_mask is not None else None

        device = src.device
        predictions = []

        with torch.no_grad():
            # 编码
            encoder_output = self.model.encode(src, src_mask)

            # 初始化解码器输入
            decoder_input = torch.full((batch_size, 1), self.processor.bos_id,
                                       dtype=torch.long, device=device)

            for step in range(self.max_length):
                # 解码
                decoder_output = self.model.decode(decoder_input, encoder_output, None, src_mask)

                # 获取下一个token
                next_token_logits = self.model.output_projection(decoder_output[:, -1, :])
                next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(1)

                decoder_input = torch.cat([decoder_input, next_token], dim=1)

                # 检查是否所有序列都结束
                if (next_token.squeeze(-1) == self.processor.eos_id).all():
                    break

            # 提取预测
            for i in range(batch_size):
                pred = decoder_input[i, 1:].cpu().numpy()  # 移除BOS
                # 截断到EOS
                eos_pos = np.where(pred == self.processor.eos_id)[0]
                if len(eos_pos) > 0:
                    pred = pred[:eos_pos[0]]
                predictions.append(pred.tolist())

        return predictions


class Trainer:
    """修复版训练器"""

    def __init__(self, model, train_loader, dev_loader, processor, config):
        self.model = model
        self.train_loader = train_loader
        self.dev_loader = dev_loader
        self.processor = processor
        self.config = config

        # 损失函数
        self.criterion = LabelSmoothingLoss(
            processor.tokenizer.vocab_size(),
            config.LABEL_SMOOTHING,
            processor.pad_id
        )

        # 优化器 - 使用标准Adam
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.LEARNING_RATE,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=1e-5  # 添加权重衰减
        )

        # 学习率调度器 - 更保守的衰减
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.995)

        # 早停机制 - 监控dev_loss
        self.early_stopping = EarlyStopping(
            patience=config.EARLY_STOP_PATIENCE,
            min_delta=config.MIN_DELTA,
            monitor='loss'  # 监控损失
        )

        # 简化解码器
        self.decoder = SimpleDecoder(model, processor, config.MAX_DECODE_LENGTH)

        # 训练状态
        self.global_step = 0
        self.best_bleu = 0.0
        self.best_dev_loss = float('inf')
        self.train_losses = []
        self.dev_losses = []
        self.bleu_scores = []
        self.learning_rates = []

        # TensorBoard
        self.writer = SummaryWriter(config.LOG_DIR)

        print(f" 修复版训练器初始化完成")
        print(f" 模型参数: {model.count_parameters():,}")
        print(f" 训练样本: {len(train_loader.dataset):,}")
        print(f" 开发样本: {len(dev_loader.dataset):,}")
        print(f" 早停设置: 监控dev_loss, 耐心值={config.EARLY_STOP_PATIENCE}, 最小改善={config.MIN_DELTA}")

    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}")

        for batch_idx, batch in enumerate(progress_bar):
            try:
                # 数据移动到设备
                src_ids = batch['src_ids'].to(self.config.DEVICE)
                tgt_ids = batch['tgt_ids'].to(self.config.DEVICE)
                src_mask = batch['src_mask'].to(self.config.DEVICE)
                tgt_mask = batch['tgt_mask'].to(self.config.DEVICE)

                # 准备输入和目标
                tgt_input = tgt_ids[:, :-1]
                tgt_output = tgt_ids[:, 1:]
                tgt_input_mask = tgt_mask[:, :-1]

                # 前向传播
                self.optimizer.zero_grad()

                output = self.model(src_ids, tgt_input,
                                    src_mask.unsqueeze(1).unsqueeze(2),
                                    tgt_input_mask)

                loss = self.criterion(output, tgt_output)

                # 检查损失是否为NaN
                if torch.isnan(loss):
                    print(f" 检测到NaN损失，跳过此批次")
                    continue

                # 反向传播
                loss.backward()

                # 梯度裁剪
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                           self.config.GRADIENT_CLIP)

                # 检查梯度爆炸
                if grad_norm > 10.0:
                    print(f" 梯度过大: {grad_norm:.2f}, 跳过更新")
                    continue

                # 更新参数
                self.optimizer.step()
                self.global_step += 1

                # 统计
                total_loss += loss.item()
                num_batches += 1
                avg_loss = total_loss / num_batches

                # 获取当前学习率
                current_lr = self.optimizer.param_groups[0]['lr']

                # 更新进度条
                progress_bar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Avg': f'{avg_loss:.4f}',
                    'LR': f'{current_lr:.2e}',
                    'Step': self.global_step
                })

                # 记录日志
                if self.global_step % self.config.LOG_EVERY == 0:
                    self.writer.add_scalar('Train/Loss', loss.item(), self.global_step)
                    self.writer.add_scalar('Train/LR', current_lr, self.global_step)
                    self.writer.add_scalar('Train/GradNorm', grad_norm, self.global_step)
                    self.learning_rates.append(current_lr)

                # 评估
                if self.global_step % self.config.EVAL_EVERY == 0:
                    dev_loss, bleu_score = self.evaluate()
                    self.dev_losses.append(dev_loss)
                    self.bleu_scores.append(bleu_score)

                    self.writer.add_scalar('Dev/Loss', dev_loss, self.global_step)
                    self.writer.add_scalar('Dev/BLEU', bleu_score, self.global_step)

                    print(f"\n Step {self.global_step}")
                    print(f"   Dev Loss: {dev_loss:.4f} (最佳: {self.best_dev_loss:.4f})")
                    print(f"   BLEU: {bleu_score:.2f} (最佳: {self.best_bleu:.2f})")

                    # 更新最佳分数
                    if dev_loss < self.best_dev_loss:
                        self.best_dev_loss = dev_loss
                        print(f" 新的最佳Dev Loss: {dev_loss:.4f}")

                    if bleu_score > self.best_bleu:
                        self.best_bleu = bleu_score
                        self.save_checkpoint('best_model.pt')
                        print(f" 新的最佳BLEU: {bleu_score:.2f}")

                    # 早停检查 - 基于dev_loss
                    self.early_stopping(dev_loss, epoch)
                    if self.early_stopping.early_stop:
                        print(f" 早停触发，最佳损失: {self.early_stopping.best_value:.4f}")
                        return avg_loss, True

                # 定期保存
                if self.global_step % self.config.SAVE_EVERY == 0:
                    self.save_checkpoint(f'checkpoint_step_{self.global_step}.pt')

            except Exception as e:
                print(f" 批次错误: {e}")
                import traceback
                traceback.print_exc()
                continue

        # 每轮结束后更新学习率
        self.scheduler.step()

        epoch_loss = total_loss / max(num_batches, 1)
        self.train_losses.append(epoch_loss)
        return epoch_loss, False

    def evaluate(self):
        """评估模型"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        predictions = []
        references = []

        with torch.no_grad():
            # 限制评估批次数量以加速
            eval_batches = list(self.dev_loader)[:min(15, len(self.dev_loader))]

            for batch in tqdm(eval_batches, desc="评估", leave=False):
                try:
                    src_ids = batch['src_ids'].to(self.config.DEVICE)
                    tgt_ids = batch['tgt_ids'].to(self.config.DEVICE)
                    src_mask = batch['src_mask'].to(self.config.DEVICE)
                    tgt_mask = batch['tgt_mask'].to(self.config.DEVICE)

                    tgt_input = tgt_ids[:, :-1]
                    tgt_output = tgt_ids[:, 1:]
                    tgt_input_mask = tgt_mask[:, :-1]

                    # 计算损失
                    output = self.model(src_ids, tgt_input,
                                        src_mask.unsqueeze(1).unsqueeze(2),
                                        tgt_input_mask)

                    loss = self.criterion(output, tgt_output)

                    if not torch.isnan(loss):
                        total_loss += loss.item()
                        num_batches += 1

                    # 生成翻译（取少量样本）
                    sample_size = min(2, src_ids.size(0))
                    batch_predictions = self.decoder.decode(
                        src_ids[:sample_size],
                        src_mask[:sample_size].unsqueeze(1).unsqueeze(2),
                        num_samples=sample_size
                    )

                    for pred, ref in zip(batch_predictions, batch['tgt_texts'][:sample_size]):
                        try:
                            pred_text = self.processor.decode(pred)
                            if pred_text.strip() and ref.strip():
                                predictions.append(pred_text)
                                references.append(ref)
                        except Exception as e:
                            continue

                except Exception as e:
                    print(f"评估批次错误: {e}")
                    continue

        avg_loss = total_loss / max(num_batches, 1)
        bleu_score = self.calculate_bleu_simple(predictions, references)

        # 打印翻译样例
        if predictions and references:
            print(f"\n 翻译样例 (共{len(predictions)}对):")
            for i in range(min(2, len(predictions))):
                print(f"  原文: {references[i][:80]}...")
                print(f"  译文: {predictions[i][:80]}...")
                print()

        self.model.train()
        return avg_loss, bleu_score

    def calculate_bleu_simple(self, predictions, references):
        """简化的BLEU计算"""
        if not predictions or not references:
            return 0.0

        try:
            from sacrebleu import sentence_bleu
            scores = []

            for pred, ref in zip(predictions[:30], references[:30]):
                if pred.strip() and ref.strip():
                    try:
                        # 计算句子级BLEU
                        score = sentence_bleu(pred, [ref]).score
                        scores.append(score)
                    except:
                        scores.append(0.0)

            return np.mean(scores) if scores else 0.0

        except Exception as e:
            print(f" BLEU计算错误: {e}")
            # 备用方案：简单的词汇重叠计算
            return self._simple_overlap_score(predictions, references)

    def _simple_overlap_score(self, predictions, references):
        """简单的词汇重叠分数"""
        scores = []
        for pred, ref in zip(predictions[:20], references[:20]):
            if pred.strip() and ref.strip():
                pred_words = set(pred.lower().split())
                ref_words = set(ref.lower().split())
                if ref_words:
                    overlap = len(pred_words & ref_words) / len(ref_words)
                    scores.append(overlap * 100)
        return np.mean(scores) if scores else 0.0

    def save_checkpoint(self, filename):
        """保存检查点"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'global_step': self.global_step,
            'best_bleu': self.best_bleu,
            'best_dev_loss': self.best_dev_loss,
            'train_losses': self.train_losses,
            'dev_losses': self.dev_losses,
            'bleu_scores': self.bleu_scores,
            'early_stopping_state': {
                'best_value': self.early_stopping.best_value,
                'counter': self.early_stopping.counter,
                'best_epoch': self.early_stopping.best_epoch
            }
        }

        torch.save(checkpoint, self.config.CHECKPOINT_DIR / filename)
        print(f" 保存模型: {filename}")

    def load_checkpoint(self, filename):
        """加载检查点"""
        checkpoint_path = self.config.CHECKPOINT_DIR / filename
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location=self.config.DEVICE)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            self.global_step = checkpoint.get('global_step', 0)
            self.best_bleu = checkpoint.get('best_bleu', 0.0)
            self.best_dev_loss = checkpoint.get('best_dev_loss', float('inf'))

            # 恢复早停状态
            if 'early_stopping_state' in checkpoint:
                es_state = checkpoint['early_stopping_state']
                self.early_stopping.best_value = es_state.get('best_value')
                self.early_stopping.counter = es_state.get('counter', 0)
                self.early_stopping.best_epoch = es_state.get('best_epoch', 0)

            print(f" 加载模型: {filename}")
            print(f"   Steps: {self.global_step}, 最佳BLEU: {self.best_bleu:.2f}, 最佳Loss: {self.best_dev_loss:.4f}")
            return True
        return False

    def plot_training_curves(self):
        """绘制训练曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        plt.style.use('default')

        # 训练损失
        if self.train_losses:
            axes[0, 0].plot(self.train_losses, 'b-', linewidth=2, label='Train Loss')
            axes[0, 0].set_title('训练损失', fontsize=14)
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)

        # 开发损失
        if self.dev_losses:
            axes[0, 1].plot(self.dev_losses, 'r-', linewidth=2, label=f'Dev Loss (Best: {self.best_dev_loss:.3f})')
            axes[0, 1].set_title('开发集损失', fontsize=14)
            axes[0, 1].set_xlabel('Evaluation')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)

        # BLEU分数
        if self.bleu_scores:
            axes[1, 0].plot(self.bleu_scores, 'g-', linewidth=2, label=f'BLEU (Best: {self.best_bleu:.2f})')
            axes[1, 0].set_title('BLEU分数', fontsize=14)
            axes[1, 0].set_xlabel('Evaluation')
            axes[1, 0].set_ylabel('BLEU Score')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

        # 学习率
        if self.learning_rates:
            axes[1, 1].plot(self.learning_rates, 'orange', linewidth=2, label='Learning Rate')
            axes[1, 1].set_title('学习率变化', fontsize=14)
            axes[1, 1].set_xlabel('Step')
            axes[1, 1].set_ylabel('LR')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.config.LOG_DIR / 'training_curves.png', dpi=300, bbox_inches='tight')
        plt.close()

    def train(self):
        """开始训练"""
        print(" 开始修复版训练...")
        print(f" 早停设置: 监控dev_loss, 耐心值={self.config.EARLY_STOP_PATIENCE}")

        try:
            for epoch in range(self.config.NUM_EPOCHS):
                print(f"\n Epoch {epoch + 1}/{self.config.NUM_EPOCHS}")

                start_time = time.time()
                epoch_loss, early_stop = self.train_epoch(epoch)
                epoch_time = time.time() - start_time

                print(f" Epoch {epoch + 1} 完成")
                print(f"   训练损失: {epoch_loss:.4f}")
                print(f"   训练时间: {epoch_time:.1f}s")
                print(f"   学习率: {self.optimizer.param_groups[0]['lr']:.2e}")

                # 每轮保存
                self.save_checkpoint(f'epoch_{epoch + 1}.pt')

                # 定期绘图
                if (epoch + 1) % 3 == 0:
                    self.plot_training_curves()

                # 早停检查
                if early_stop:
                    print(f" 早停触发，训练结束于Epoch {epoch + 1}")
                    print(f"   最佳Dev Loss: {self.early_stopping.best_value:.4f}")
                    print(f"   最佳BLEU: {self.best_bleu:.2f}")
                    break

                # 如果dev loss太高，可能有问题
                if hasattr(self, 'dev_losses') and len(self.dev_losses) > 0:
                    latest_dev_loss = self.dev_losses[-1]
                    if latest_dev_loss > 10.0:
                        print(f" Dev loss过高 ({latest_dev_loss:.2f})，可能需要调整超参数")

            print(f" 训练完成!")
            print(f"   最终最佳BLEU: {self.best_bleu:.2f}")
            print(f"   最终最佳Dev Loss: {self.best_dev_loss:.4f}")

        except KeyboardInterrupt:
            print("\n 训练被用户中断")
            print(f"   当前最佳BLEU: {self.best_bleu:.2f}")
            print(f"   当前最佳Dev Loss: {self.best_dev_loss:.4f}")
        except Exception as e:
            print(f"\n 训练错误: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.plot_training_curves()
            self.writer.close()
            print(f" 训练曲线已保存到: {self.config.LOG_DIR / 'training_curves.png'}")
