"""
简单的序列到序列任务:数字加法

这是一个简化的Transformer应用示例,用于学习如何训练和使用Transformer。
任务:给定两个数字的字符串表示,预测它们的和。

例如:
  输入: "12+34"
  输出: "46"

这个任务虽然简单,但包含了完整的训练流程。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import random
import numpy as np


# ============================================================
# 1. 数据集生成
# ============================================================

class AdditionDataset(Dataset):
    """
    生成加法数据集
    
    示例:
      "25+17" -> "42"
      "100+5" -> "105"
    """
    
    def __init__(self, num_samples=10000, max_num=999):
        """
        参数:
            num_samples: 生成多少个样本
            max_num: 数字的最大值
        """
        self.num_samples = num_samples
        self.max_num = max_num
        
        # 定义词汇表
        # 包括数字0-9, 加号, 以及特殊token
        self.vocab = {
            '<pad>': 0,  # padding
            '<sos>': 1,  # start of sequence
            '<eos>': 2,  # end of sequence
            '+': 3,
        }
        
        # 添加数字0-9
        for i in range(10):
            self.vocab[str(i)] = i + 4
        
        self.idx2token = {v: k for k, v in self.vocab.items()}
        self.vocab_size = len(self.vocab)
        
        # 生成数据
        self.data = self._generate_data()
        
    def _generate_data(self):
        """生成加法问题和答案"""
        data = []
        
        for _ in range(self.num_samples):
            # 随机生成两个数
            a = random.randint(0, self.max_num)
            b = random.randint(0, self.max_num)
            
            # 计算结果
            result = a + b
            
            # 转换为字符串
            question = f"{a}+{b}"
            answer = str(result)
            
            data.append((question, answer))
        
        return data
    
    def encode(self, text):
        """将文本编码为token序列"""
        return [self.vocab[char] for char in text]
    
    def decode(self, tokens):
        """将token序列解码为文本"""
        return ''.join([self.idx2token[t] for t in tokens if t not in [0, 1, 2]])
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        question, answer = self.data[idx]
        
        # 编码
        src = self.encode(question)
        tgt = self.encode(answer)
        
        # 添加 sos 和 eos
        tgt_input = [self.vocab['<sos>']] + tgt
        tgt_output = tgt + [self.vocab['<eos>']]
        
        return {
            'src': torch.tensor(src, dtype=torch.long),
            'tgt_input': torch.tensor(tgt_input, dtype=torch.long),
            'tgt_output': torch.tensor(tgt_output, dtype=torch.long),
            'question': question,
            'answer': answer
        }


def collate_fn(batch):
    """
    批处理函数,处理不同长度的序列
    """
    src = [item['src'] for item in batch]
    tgt_input = [item['tgt_input'] for item in batch]
    tgt_output = [item['tgt_output'] for item in batch]
    
    # Padding
    src_padded = nn.utils.rnn.pad_sequence(src, batch_first=True, padding_value=0)
    tgt_input_padded = nn.utils.rnn.pad_sequence(tgt_input, batch_first=True, padding_value=0)
    tgt_output_padded = nn.utils.rnn.pad_sequence(tgt_output, batch_first=True, padding_value=0)
    
    return {
        'src': src_padded,
        'tgt_input': tgt_input_padded,
        'tgt_output': tgt_output_padded,
        'questions': [item['question'] for item in batch],
        'answers': [item['answer'] for item in batch]
    }


# ============================================================
# 2. 简化的Transformer模型 (使用PyTorch内置)
# ============================================================

class SimpleTransformer(nn.Module):
    """
    使用PyTorch内置的Transformer
    这样可以专注于训练流程,而不是实现细节
    """
    
    def __init__(self, vocab_size, d_model=128, nhead=4, num_layers=2, dim_feedforward=512, dropout=0.1):
        super(SimpleTransformer, self).__init__()
        
        self.d_model = d_model
        self.vocab_size = vocab_size
        
        # 词嵌入
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 位置编码 (简化版:可学习)
        self.pos_embedding = nn.Embedding(100, d_model)
        
        # Transformer
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        
        # 输出层
        self.fc_out = nn.Linear(d_model, vocab_size)
        
    def forward(self, src, tgt):
        """
        src: [batch_size, src_len]
        tgt: [batch_size, tgt_len]
        """
        batch_size, src_len = src.shape
        _, tgt_len = tgt.shape
        
        # 创建位置索引
        src_pos = torch.arange(0, src_len, device=src.device).unsqueeze(0).expand(batch_size, -1)
        tgt_pos = torch.arange(0, tgt_len, device=tgt.device).unsqueeze(0).expand(batch_size, -1)
        
        # 嵌入 + 位置编码
        src_embedded = self.embedding(src) + self.pos_embedding(src_pos)
        tgt_embedded = self.embedding(tgt) + self.pos_embedding(tgt_pos)
        
        # 创建掩码
        tgt_mask = self.transformer.generate_square_subsequent_mask(tgt_len).to(src.device)
        
        # Transformer
        output = self.transformer(
            src_embedded,
            tgt_embedded,
            tgt_mask=tgt_mask
        )
        
        # 输出层
        output = self.fc_out(output)
        
        return output


# ============================================================
# 3. 训练
# ============================================================

def train_epoch(model, dataloader, optimizer, criterion, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    
    for batch in dataloader:
        src = batch['src'].to(device)
        tgt_input = batch['tgt_input'].to(device)
        tgt_output = batch['tgt_output'].to(device)
        
        # 前向传播
        output = model(src, tgt_input)
        
        # 计算损失
        output = output.reshape(-1, output.shape[-1])
        tgt_output = tgt_output.reshape(-1)
        
        loss = criterion(output, tgt_output)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def evaluate(model, dataloader, dataset, device, num_examples=5):
    """评估模型"""
    model.eval()
    correct = 0
    total = 0
    
    examples = []
    
    with torch.no_grad():
        for batch in dataloader:
            src = batch['src'].to(device)
            questions = batch['questions']
            answers = batch['answers']
            
            batch_size = src.shape[0]
            
            for i in range(batch_size):
                # 贪心解码
                src_i = src[i:i+1]
                
                # 从 <sos> 开始
                tgt = torch.tensor([[dataset.vocab['<sos>']]], device=device)
                
                for _ in range(10):  # 最多生成10个字符
                    output = model(src_i, tgt)
                    next_token = output[:, -1, :].argmax(dim=-1)
                    
                    tgt = torch.cat([tgt, next_token.unsqueeze(0)], dim=1)
                    
                    # 如果生成了 <eos>,停止
                    if next_token.item() == dataset.vocab['<eos>']:
                        break
                
                # 解码
                predicted = dataset.decode(tgt.squeeze().tolist())
                
                # 检查是否正确
                if predicted == answers[i]:
                    correct += 1
                
                total += 1
                
                # 保存示例
                if len(examples) < num_examples:
                    examples.append({
                        'question': questions[i],
                        'answer': answers[i],
                        'predicted': predicted,
                        'correct': predicted == answers[i]
                    })
    
    accuracy = correct / total if total > 0 else 0
    
    return accuracy, examples


# ============================================================
# 4. 主程序
# ============================================================

def main():
    print("="*60)
    print("Transformer 实战:数字加法")
    print("="*60)
    
    # 设置随机种子
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    # 创建数据集
    print("\n创建数据集...")
    train_dataset = AdditionDataset(num_samples=10000, max_num=99)
    test_dataset = AdditionDataset(num_samples=1000, max_num=99)
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    print(f"词汇表大小: {train_dataset.vocab_size}")
    
    # 数据加载器
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, collate_fn=collate_fn)
    
    # 创建模型
    print("\n创建模型...")
    model = SimpleTransformer(
        vocab_size=train_dataset.vocab_size,
        d_model=128,
        nhead=4,
        num_layers=2,
        dim_feedforward=512,
        dropout=0.1
    ).to(device)
    
    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")
    
    # 优化器和损失函数
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # 忽略padding
    
    # 训练
    print("\n开始训练...")
    print("-"*60)
    
    num_epochs = 10
    best_accuracy = 0
    
    for epoch in range(num_epochs):
        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # 评估
        accuracy, examples = evaluate(model, test_loader, test_dataset, device)
        
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"  训练损失: {train_loss:.4f}")
        print(f"  测试准确率: {accuracy*100:.2f}%")
        
        # 显示示例
        if (epoch + 1) % 2 == 0:
            print("\n  示例预测:")
            for ex in examples:
                status = "✓" if ex['correct'] else "✗"
                print(f"    {status} {ex['question']} = {ex['answer']} (预测: {ex['predicted']})")
            print()
        
        # 保存最佳模型
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), 'best_model.pth')
    
    print("="*60)
    print(f"训练完成! 最佳准确率: {best_accuracy*100:.2f}%")
    print("="*60)


if __name__ == "__main__":
    main()
