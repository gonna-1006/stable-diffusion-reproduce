# 中文情感分析：基于 Transformer 的文本情感分类

本项目使用 Transformer 模型实现**中文文本的情感分类**（如 “正面”“负面” 情感判断），并针对**分词不准确**“训练不稳定” 等问题进行了优化。

## 项目结构



```
mini_transformer/
├── README.md          
├── train.py           # 训练主程序
├── transformer.py     # Transformer模型定义
├── config.json        # 参数配置文件
├── result/            # 训练结果图
└── data/              # 数据目录（需自行准备训练/测试文本）
         ├── train.txt      # 训练数据
         └── test.txt       # 测试数据
         └── sentiment\_dict.txt # 自定义分词词典
 ── data/
```

## 环境依赖
*   Python 3.8+
*   PyTorch 1.10+
*   `jieba`
*   `matplotlib`
*   `json5`

## 使用说明
### 1. 数据准备
在 `data/` 目录下准备训练和测试文本，**每行对应一个样本**，格式为 `标签 文本内容`：
```
正面 这部电影非常好看，我很喜欢
负面 这家餐厅的服务太差了
```


### 2. 配置参数

修改 `config.json` 调整模型与训练参数：

```
{
      "data": {
         "train\_path": "data/train.txt",
         "test\_path": "data/test.txt"
       },
       "model": {
         "d\_model": 128,    // 词嵌入维度
         "n\_layers": 2,     // Transformer 编码器层数
         "n\_heads": 4,      // 多头注意力的“头数”
         "d\_ff": 256,       // 前馈网络隐藏层维度
         "num\_classes": 2,  // 情感类别数
         "dropout": 0.1     // Dropout 正则化率
       },
       "training": {
         "lr": 0.001,       // 学习率
         "batch\_size": 8,   // 批次大小
         "epochs": 30,      // 训练轮数
         "max\_seq\_len": 30  // 文本最大长度
       }
}
```

### 4. 运行训练
执行训练脚本：

```
python train.py
```

## 遇见的问题
### 1. 模型测试准确率始终为 0.5
问题：在训练过程中发现模型测试准确率始终为 0.5，证明模型可能是随机猜测水平，猜测可能是因为中文分词错误导致模型无法捕捉情感特征。

解决：使用中文分词工具，并修改了`SentimentDataset`中的分词逻辑。
![img.png](result/img.png)
### 2. 分词导致大量未知词
问题：预测结果中出现大量 `<unk>`，导致模型无法捕捉文本语义。

解决：我创建了 `sentiment_dict.txt`，手动添加关键情感词，强制 `jieba` 保留整体分词。同时扩充训练数据量，让词汇表自动收录更多高频词，减少未知词比例。
![img_1.png](result/img_1.png)
### 3. 测试准确率远低于训练准确率
问题：在训练过程中发现，训练集准确率很高，如 90%+，但测试集准确率却常为60%。猜测模型在训练集过拟合，泛化能力差。

解决：1.提高 `dropout` 正则化率，随机丢弃更多神经元，增强泛化。
     2.扩充了测试集样本量，增加训练量。
![img_2.png](result/img_2.png)
### 4. 过拟合
问题：训练集表现持续提升，但测试集波动大且准确率低于训练集。猜测测试集样本少或模型后期过拟合，导致泛化能力不稳定

解决：使用早停机制，监控测试损失，连续若干轮无改进则停止，并保存最优模型。

![img_3.png](result/img_3.png)
改进后：
![img_4.png](result/img_4.png)

## 训练结果
![img_5.png](result/img_5.png)
![img_6.png](result/img_6.png)