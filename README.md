# Stable Diffusion 图像生成实验

## 项目概况

Stable Diffusion 图像生成实验项目 

本项目基于 Stable Diffusion WebUI 实现不同风格的图像生成，通过调整提示词（Prompt）和参数探究风格关键词对生成结果的影响。

一、项目介绍 

1. 核心目标：生成3-5张风格差异显著的图像，验证文本引导生成能力，分析风格关键词与图像质量的关联。 并使用 img2img 模式将草图转换为高质量图。

2. 技术栈：Stable Diffusion WebUI v1.10.1 、 Stable Diffusion v1-5 模型 、 CLIP 文本编码器 、 AutoDL 云服务器；

3. 交付内容：含写实、动漫、油画、科幻、极简5种风格图像、实验报告、项目配置说明及修改代码。 &#x20;

二、项目结构
```
stable-diffusion-image-generation/
├── models/                    # 模型存放目录
│   ├── Stable-diffusion/      # 主模型目录
│   │   └── README.md          # 主模型下载链接及存放路径说明
│   └── clip/                  # CLIP 模型目录
│       └── README.md          # CLIP 模型下载方法及路径说明
├── outputs/                   # 生成的风格图像
├── scripts/                   # 自定义修改代码
│   └── modified-modules.py    # 调整 CLIP 模型本地加载路径的关键代码
├── report.md                  # 实验报告
└── README.md                  # 项目总说明
```
三、 环境配置 &#x20;

1.  硬件环境 &#x20;

 ①云服务器：AutoDL 容器，GPU：3090，显存16GB;

②存储：系统盘30GB（存放WebUI及依赖），数据盘50GB（存放模型和图像） &#x20;

2. 软件依赖 &#x20;
：Python 3.10 &#x20;、 PyTorch 2.1.2 &#x20;

3. 主要模型： ① Stable Diffusion 主模型 ；② CLIP 模型 ；

## 运行步骤

1.  **连接服务器并启动 WebUI**：

SSH连接服务器后，进入WebUI目录 
```
cd /root/autodl-tmp/projects/stable-diffusion-webui
```
激活虚拟环境
```
source venv/bin/activate 
```
启动服务（支持远程访问）
```
./webui.sh --listen
```
2. **访问 WebUI 界面**：
```
    在浏览器输入 `http://服务器IP:7860`，进入图形化界面。
```
3. **生成图像**：

*   在 “Prompt” 框输入风格提示词，“Negative Prompt” 输入优化词。

*   设置参数：采样方法、步数、CFG Scale、分辨率。

*   点击 “Generate” 生成，图像自动保存到 `outputs/`。

## 实验结果

1. 通过设计不同风格关键词，成功生成 5 类图像：

*   赛博朋克风格：`realistic, 8K` 关键词提升细节清晰度；
*   动漫风格：`anime, manga line art` 呈现手绘质感；
*   油画风格：`oil painting, brush strokes` 模拟笔触效果；
*   科幻风格：`sci-fi, cyberpunk` 营造未来城市氛围；
*   莫奈风格：`minimalism, masterpiece` 简化线条与色彩。
    详细分析见 `report.md`。
2. 通过使用 img2img 模式将草图转换为高质量图

## 备注

*   项目核心修改：通过 `scripts/``modified-modules.py` 调整 CLIP 模型本地加载路径，解决远程下载失败问题。

*   由于模型体积过大未直接提交至仓库，需通过上述链接下载后存放至指定路径。