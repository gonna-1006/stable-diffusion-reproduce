# Stable Diffusion 图像生成报告

## 一、实验目的

1.  掌握 Stable Diffusion WebUI 的基础操作（模型加载、参数配置、图像生成）。

2.  验证 “风格关键词决定图像基调” 的假设，生成 3-5 张风格差异显著的图像。

3.  记录参数调整过程，总结提升图像质量的方法。

## 二、实验环境

| 类别       | 具体配置                                   |
| -------- | -------------------------------------- |
| 服务器      | AutoDL 容器（GPU：NVIDIA Tesla T4，16GB 显存） |
| WebUI 版本 | v1.10.1                                |
| 主模型      | v1-5-pruned-emaonly.safetensors        |
| CLIP 模型  | openai/clip-vit-large-patch14          |
| 系统环境     | Linux Ubuntu 20.04，Python 3.10         |
| 核心依赖     | PyTorch 2.1.2，CUDA 12.1                |

## 三、实验过程与结果分析

### 1. 赛博朋克风格图像

*   **Prompt**：`a cyberpunk girl, wearing glowing goggles, standing in the rain at night, ultra detailed, &k, by greg rutkowski`

*   **参数**：采样方法 Euler a，步数 20，CFG Scale7，分辨率 512x512

*   **生成图像**：`outputs/img1-赛博朋克.png`
![img_4.png](outpus/img_4.png)

*   **改进1**：
    *   在原有赛博朋克 prompt 里加 realistic ，变成 “a cyberpunk girl, wearing glowing goggles, standing in the rain at night, ultra detailed, 8k, by greg rutkowski, realistic” ，生成后看人物、场景的真实感变化。
    * 加 neon-lit raincoat acid rain：场景更有赛博朋克的 “反乌托邦” 氛围
    * 换 8k photorealistic：比原 realistic 更强调 “照片级真实”，人物皮肤纹理、雨水反光更贴近现实摄影。
![00010-123112812.png](..%2F..%2Fsd-image%2F00010-123112812.png)
*   **改进2**：
    * 强化光影与场景冲突：a cyberpunk girl, neon-lit raincoat, glowing goggles reflecting neon signs, standing in acid rain at midnight, hyper-detailed cyberpunk city background, 8k photorealistic, by greg rutkowski and artgerm
    ![img_5.png](outpus/img_5.png)
### 2. 动漫风格图像


*   **Prompt**：`anime girl, silver hair with starry highlights, standing in a magic cherry blossom forest at night,vibrant colors,glowing kimono, big reflective eyes, by Makoto Shinkai, 8k anime illustration, ultra detailed`

*   **Negative Prompt**：`3D, realistic, blurry`

*   **参数**：采样方法 DPM++ 2M Karras，步数 25，CFG Scale8，分辨率 928x496

*   **生成图像**：`outputs/img2-日系动漫.png`

![img_3.png](outpus/img_3.png)
*   **修改**：

    *   尝试去掉`vibrant colors`后，图像色调灰暗，偏离动漫风格，故保留该关键词。

### 3. 油画风格图像

*   **Prompt**：`a peaceful river scene,, oil painting style, impressionism, best quality`

*   **Negative Prompt**：`photorealistic, sharp edges`

*   **参数**：采样方法 Heun，步数 40，CFG Scale6，分辨率 928x496

*   **生成图像**：`outputs/img3-油画.png`

![img_2.png](outpus/img_2.png)

*   **修改**：


   * * 成模仿莫奈风格，prompt 改为 “a peaceful river scene, impressionist style, by Claude Monet, masterpiece, best quality” ，生成图像**
![img_1.png](outpus/img_1.png)

### 4. 科幻风格图像

*   **Prompt**：`Futuristic city, flying cars, neon lights, cyberpunk style`

*   **Negative Prompt**：`old, low tech, blurry`

*   **参数**：采样方法 Euler，步数 35，CFG Scale9，分辨率 512x512

*   **生成图像**：`outputs/img4-sci-fi.png`
* 
![img.png](outpus/img.png)
*   **修改**：
    *   `cyberpunk style`和`neon lights`营造了赛博朋克夜景，`rain`增加画面层次感。
    *   CFG Scale 从 7 调至 9 后，建筑细节更丰富（更贴近 Prompt 描述），但过高易出现过曝。
### 5. 使用 img2img 模式将草图转换为高质量图

*   **Prompt**：`cute child care robo, round head with hood,miendyface,cartoonsyle,simple lines sketdh to high detal, warmcolors, paste!palete, sk,utra-detaled,in the sye of hidren' ilustrato`

*   **参数**：步数 23，CFG Scale5，分辨率 512x512

*   **生成图像**：

![img_7.png](outpus/img_7.png)

*   **修改**：

    *  Denoising strength越小越接近草图，越大创新度越高。

![img_8.png](outpus/img_8.png)

## 四、实验结论



1.  **风格关键词的核心作用**：风格关键词是决定图像风格的关键，直接影响视觉基调。

2.  **参数调整规律**：

*   步数：20-30 步可满足基础需求，步数增加（>30）细节提升但耗时增加；

*   CFG Scale：5-7 平衡创意与准确性，过高（>9）易生硬，过低（<5）易偏离描述。

3. **反向提示词价值**：`blurry`、`low quality`等词可显著减少噪声，提升图像质量。

