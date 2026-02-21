# TinyStories-GPT2-medium: 温柔治愈小故事生成器

A lightweight GPT2-medium model fine-tuned on the TinyStories dataset, specialized in generating warm, healing, and whimsical short stories with delicate sensory descriptions and stable emotional tones.

基于GPT2-medium微调的轻量级模型，专注生成「温柔治愈、带生活化童趣」的英文短篇小故事，核心优势是**细腻的感官描写**和**稳定的温暖情绪基调**，区别于通用GPT2的“疯批跑题”特性，全程无暗黑/惊悚/无厘头元素。
## ⚠️ 重要说明：模型文件获取方式

由于代码托管平台对单个文件大小的限制，本仓库仅包含代码和配置文件。**完整的模型权重文件 (`model.safetensors`) 请通过网盘下载。**

### 📥 网盘下载链接

*   **文件内容**：完整的模型文件夹（包含所有配置文件、tokenizer、以及模型权重 `model.safetensors`，仅model.safetensors需要百度网盘下载其余可以直接下载）
*   **下载链接**：https://pan.baidu.com/s/1XyzBPyFqsl5fFvWWSrR_Hg 
*   **提取码**：`eew5`
*   **有效期**：如果链接失效，请在 Issues 中留言，我会及时更新。
## 📚 模型基础信息

|项目|详情|
|---|---|
|基础模型|gpt2-medium (OpenAI)|
|微调数据集|TinyStories (儿童向温馨小故事英文数据集，聚焦日常小美好与轻量情感)|
|模型大小|~355M 参数（轻量级，部署门槛低）|
|核心能力|续写/生成温柔治愈风格的英文小故事、日常场景感官描写、轻量情感表达|
|硬件要求|GPU：≥4G 显存（推理速度快）；CPU：任意（可运行，速度稍慢）|
|适用场景|治愈系文本创作、儿童小故事生成、日常小确幸场景续写、轻量情感文案创作|
## ✨ 核心特色

### 1. 风格独一档，情绪稳定

- 全程保持「温柔治愈+生活化童趣」基调，无疯批跑题、无暗黑惊悚、无无厘头对话；

- 适配轻量情感场景：一见钟情、秋日怅然、日常小确幸、自然治愈等，情绪表达细腻不刻意。

### 2. 感官描写能力突出

擅长捕捉多维度感官细节，让文字有画面感：

- 触觉：如 "warm sense of peace wrap around me like a soft woolen blanket"

- 嗅觉：如 "the smell of old paper and ink wrapping around me like a familiar hug"

- 视觉：如 "maple leaves glimmered in the soft golden glow of late afternoon"

### 3. 轻量易用，部署成本低

- 仅355M参数，无需高端显卡，普通笔记本CPU/GPU均可运行；

- 兼容Hugging Face Transformers生态，调用方式与通用GPT2完全一致，无额外学习成本。

## 🚀 快速开始

### 1. 安装依赖

确保环境安装核心依赖（Python 3.8+ 推荐）：

```bash
pip install transformers>=4.30.0 torch>=2.0.0
```

### 2. 基础使用示例

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# 替换为你的Hugging Face用户名+模型仓库名
MODEL_ID = "你的HF用户名/tinystories-gpt2-medium-charming"

# 1. 加载分词器（GPT2需手动绑定pad_token）
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token  # GPT2默认无pad_token，必须绑定

# 2. 加载模型（自动适配CUDA/CPU，优化内存占用）
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    low_cpu_mem_usage=True,  # 减少CPU内存占用（尤其低配设备）
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,  # 精度适配
    device_map="auto"  # 自动分配设备
).to(device)

# 3. 输入温柔风格的故事开头（推荐：带感官细节的日常场景）
prompt = "In the soft golden glow of the late afternoon, I sat on a weathered wooden bench by the little stream in the park, listening to the gentle rustle of maple leaves and the gurgle of water, and felt a warm sense of peace wrap around me like a soft woolen blanket"

# 4. 编码输入文本
inputs = tokenizer(
    prompt,
    return_tensors="pt",
    padding=True,
    truncation=True  # 防止输入过长
).to(device)

# 5. 生成故事（最优参数组合，平衡创造力与逻辑）
with torch.no_grad():  # 禁用梯度计算，节省显存
    outputs = model.generate(
        **inputs,
        max_length=300,        # 生成文本最大长度（建议200-400）
        temperature=0.92,      # 创造力控制：0.92为最优值
        top_p=0.95,            # 核采样，保证文本合理性
        repetition_penalty=1.08,# 抑制重复，避免语句卡顿
        do_sample=True,        # 开启采样，生成更自然
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        num_return_sequences=1 # 仅生成1个版本（可调整为多版本对比）
    )

# 6. 解码并优雅输出生成结果
generated_story = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("=== 🌟 生成的温柔小故事 🌟 ===")
print(generated_story)
```

### 3. 关键参数说明

|参数|推荐值范围|核心作用|
|---|---|---|
|max_length|200-400|生成文本长度上限：<200 则故事不完整，>400 易出现场景跳脱（GPT2-medium 架构限制）|
|temperature|0.90-0.95|创造力调节：<0.9 偏保守（文本平淡），>0.95 易跳脱场景（但更有脑洞）|
|top_p|0.93-0.97|核采样阈值：保留对应概率的词，值越低文本越保守，越高越灵活|
|repetition_penalty|1.05-1.10|重复惩罚：>1.1 易导致语句不流畅，<1.05 易出现重复文本|
|do_sample|True|必须开启：关闭后生成文本机械、无创造力（失去模型核心优势）|

## ⚠️ 注意事项

- PadToken 必须设置：GPT2 系列模型无默认pad_token，未绑定eos_token会导致生成时报错；

- 输入场景适配：建议输入「带感官细节的日常场景开头」（如公园、旧书店、夏夜草地），更能发挥模型的治愈风格优势；

- 语言限制：模型基于英文数据集微调，仅支持英文文本生成，暂不支持中文；

- 长文本逻辑：生成长度超过 400 tokens 后，可能出现场景跳脱（如从 “公园” 跳到 “闪电彩虹”），属 GPT2-medium 架构特性，建议控制在 200-400 tokens；

- CPU 运行提示：无 NVIDIA 显卡时，模型会自动切换到 CPU 运行，速度约为 GPU 的 1/5-1/10，属正常现象。

## 🙏 致谢

- 基础模型：OpenAI GPT2-medium；

- 微调数据集：TinyStories；

- 技术框架：Hugging Face Transformers。
