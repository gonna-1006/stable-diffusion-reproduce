import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json5
import matplotlib.pyplot as plt
import jieba
from tqdm import tqdm  # 进度条
from transformer import TransformerClassifier  # 导入模型
import os

# 中文字体
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

with open("config.json", "r", encoding="utf-8") as f:
    config = json5.load(f)

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")


class SentimentDataset(Dataset):
    def __init__(self, file_path, max_seq_len=20):
        self.data = self.load_data(file_path)
        self.max_seq_len = max_seq_len
        # 构建词汇表
        self.word2idx, self.label2idx = self.build_vocab()
        self.idx2label = {v: k for k, v in self.label2idx.items()}
        self.vocab_size = len(self.word2idx)

    def load_data(self, file_path):
        """加载数据，返回文本, 标签列表"""
        data = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    label, text = line.split(" ", 1)
                    data.append((text, label))
        return data

    def build_vocab(self):
        """构建词汇表"""
        word_counts = {}
        labels = set()
        # 初始化特殊符号
        word2idx = {
            "<pad>": 0,
            "<unk>": 1,
            "<cls>": 2  # 句子级特征token
        }
        # 统计词频
        for text, label in self.data:
            labels.add(label)
            for word in jieba.cut(text):
                word_counts[word] = word_counts.get(word, 0) + 1
        # 添加数据中的词
        for word in word_counts:
            word2idx[word] = len(word2idx)
        # 标签映射
        label2idx = {label: i for i, label in enumerate(labels)}
        return word2idx, label2idx

    def text_to_ids(self, text):
        """文本转索引，开头添加<cls>"""
        words = list(jieba.cut(text))
        ids = [self.word2idx["<cls>"]] + [self.word2idx.get(word, 1) for word in words]
        # 截断/填充
        if len(ids) > self.max_seq_len:
            ids = ids[:self.max_seq_len]
        else:
            ids += [0] * (self.max_seq_len - len(ids))  # <pad>的索引是0
        return ids

    def __getitem__(self, idx):
        """返回文本张量、标签张量、布尔类型mask"""
        text, label = self.data[idx]
        text_ids = self.text_to_ids(text)
        label_id = self.label2idx[label]
        # 生成布尔类型mask：True表示填充位置（需要屏蔽），False表示有效位置
        mask = torch.tensor([tid == self.word2idx["<pad>"] for tid in text_ids], dtype=torch.bool)
        return (
            torch.tensor(text_ids, dtype=torch.long),
            torch.tensor(label_id, dtype=torch.long),
            mask
        )

    def __len__(self):
        return len(self.data)


# 加载数据集
train_dataset = SentimentDataset(
    config["data"]["train_path"],
    max_seq_len=config["training"]["max_seq_len"]
)
test_dataset = SentimentDataset(
    config["data"]["test_path"],
    max_seq_len=config["training"]["max_seq_len"]
)
# 同步测试集词汇表
test_dataset.word2idx = train_dataset.word2idx
test_dataset.label2idx = train_dataset.label2idx
test_dataset.vocab_size = len(train_dataset.word2idx)

# 创建数据加载器
train_loader = DataLoader(
    train_dataset,
    batch_size=config["training"]["batch_size"],
    shuffle=True
)
test_loader = DataLoader(
    test_dataset,
    batch_size=config["training"]["batch_size"],
    shuffle=False
)

# 初始化模型、损失函数、优化器
model = TransformerClassifier(
    vocab_size=train_dataset.vocab_size,
    d_model=config["model"]["d_model"],
    n_layers=config["model"]["n_layers"],
    n_heads=config["model"]["n_heads"],
    d_ff=config["model"]["d_ff"],
    num_classes=config["model"]["num_classes"],
    dropout=config["model"]["dropout"]
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=config["training"]["lr"])

# 记录训练指标
train_losses = []
test_losses = []
train_accs = []
test_accs = []

# 训练循环
for epoch in range(config["training"]["epochs"]):
    model.train()
    train_loss = 0.0
    correct = 0
    total = 0

    loop = tqdm(train_loader, total=len(train_loader), leave=True)
    for texts, labels, masks in loop:
        texts = texts.to(device)
        labels = labels.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(texts, masks)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        # 计算准确率
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        train_loss += loss.item()
        loop.set_description(f"Epoch [{epoch + 1}/{config['training']['epochs']}]")
        loop.set_postfix(loss=loss.item())

    # 训练集指标
    avg_train_loss = train_loss / len(train_loader)
    train_acc = correct / total
    train_losses.append(avg_train_loss)
    train_accs.append(train_acc)

    # 测试集评估
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for texts, labels, masks in test_loader:
            texts = texts.to(device)
            labels = labels.to(device)
            masks = masks.to(device)

            outputs = model(texts, masks)
            loss = criterion(outputs, labels)
            test_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    # 测试集指标
    avg_test_loss = test_loss / len(test_loader)
    test_acc = correct / total
    test_losses.append(avg_test_loss)
    test_accs.append(test_acc)

    print(f"Epoch {epoch + 1}:")
    print(f"训练损失: {avg_train_loss:.4f}, 训练准确率: {train_acc:.4f}")
    print(f"测试损失: {avg_test_loss:.4f}, 测试准确率: {test_acc:.4f}\n")

# 保存模型
torch.save(model.state_dict(), "result/sentiment_model.pth")
print("模型已保存为 sentiment_model.pth")

# 绘制曲线
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label="训练损失")
plt.plot(test_losses, label="测试损失")
plt.title("损失曲线")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(train_accs, label="训练准确率")
plt.plot(test_accs, label="测试准确率")
plt.title("准确率曲线")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("result/training_curves.png")
plt.show()



