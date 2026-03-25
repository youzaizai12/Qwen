本项目提供了 Qwen1.5、Qwen2.5、Qwen3 系列大模型的本地下载、命令行交互、Web 可视化交互的完整实现方案，支持 CPU/GPU 运行，开箱即用。

## 目录

- [环境准备](#环境准备)

- [模型下载](#模型下载)

- 快速开始

  - [命令行交互](#命令行交互)
  - [Web 界面交互](#web界面交互)

  

- [文件说明](#文件说明)

- [常见问题](#常见问题)

## 环境准备

### 1. 安装 Python 依赖

```
# 基础依赖
pip install torch transformers gradio modelscope

# 可选：如果使用GPU，确保安装对应版本的PyTorch（参考官网https://pytorch.org/）
# 例如CUDA 12.6版本
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

### 2. 硬件要求

- **CPU 运行**：任意 x86/ARM 架构 CPU，建议内存≥16GB（0.5B 模型）/≥32GB（4B 模型）
- **GPU 运行**：NVIDIA 显卡，显存≥4GB（0.5B 模型）/≥8GB（4B 模型），需安装 CUDA 驱动

## 模型下载

本项目提供download_model.py脚本用于下载 Qwen 系列模型，支持以下模型：

- Qwen1.5-0.5B-Chat
- Qwen2.5-0.5B-Instruct
- Qwen3-4B

### 下载指定模型

修改download_model.py中的模型名称后运行：

```
# download_model.py 示例（下载Qwen3-4B）
from modelscope import snapshot_download

model_dir = snapshot_download(
    "qwen/Qwen3-4B",  # 替换为需要的模型名称
    cache_dir="./"     # 下载到当前目录
)

print("模型下载完成，路径：", model_dir)
```

运行下载脚本：

```
python download_model.py
```

> 下载完成后，记录模型的本地路径（如`./qwen/Qwen3-4B`），后续需配置到代码中。

## 快速开始

### 命令行交互

修改对应模型的脚本（如15.py/25.py/3.py）中的模型路径，运行即可实现命令行交互：

#### 示例（Qwen3-4B）

```
# 3.py
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# 配置模型路径（替换为你的实际路径）
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model_path = './qwen/Qwen3-4B'

# 加载模型和Tokenizer
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype="auto",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# 定义对话提示
prompt = "简单介绍一下你自己"
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": prompt}
]

# 格式化对话并生成回复
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)
model_inputs = tokenizer([text], return_tensors="pt").to(device)

generated_ids = model.generate(
    model_inputs.input_ids,
    max_new_tokens=512
)
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]

# 输出结果
print("格式化后的对话文本：")
print(text)
print("\n模型回复：")
print(tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0])
```

运行命令：

```
python 3.py      #Qwen3-4B
# 或
python 15.py     #Qwen1.5-0.5B-Chat
# 或
python 25.py     #Qwen2.5-0.5B-Instruct
```

### Web 界面交互

修改web_demo.py中的模型路径，启动 Web 可视化聊天界面：

#### 1. 配置模型路径

```
# web_demo.py
DEFAULT_CKPT_PATH = "D:\\大模型应用开发\\案例四\\Q3\\qwen\\Qwen3-4B"  # 替换为你的模型路径
```

#### 2. 启动 Web 服务

```
# 基本启动（自动打开浏览器，端口8000）
python web_demo.py

# 可选参数
python web_demo.py \
  --cpu-only  # 强制使用CPU运行
  --share     # 生成公网可访问链接
  --server-port 8080  # 自定义端口
  --server-name 0.0.0.0  # 允许局域网访问
```

#### 3. 使用说明

- 浏览器访问 `http://127.0.0.1:8000` 即可进入聊天界面

- 支持功能：

  - 实时流式回复
  - 清除聊天历史
  - 重新生成回复
  - 多轮对话记忆

  

## 文件说明

表格

|     文件名称      |                 功能说明                 |
| :---------------: | :--------------------------------------: |
|       15.py       |     Qwen1.5-0.5B-Chat 命令行交互脚本     |
|       25.py       |   Qwen2.5-0.5B-Instruct 命令行交互脚本   |
|       3.py        |         Qwen3-4B 命令行交互脚本          |
| download_model.py |  模型下载脚本（支持切换不同 Qwen 模型）  |
|    web_demo.py    | Web 可视化聊天界面（适配 Qwen1.5/2.5/3） |

## 常见问题

### 1. 运行时提示 "pad_token_id 未设置"

解决方案：脚本中已自动添加以下代码，无需手动处理：

```
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
```

### 2. GPU 内存不足

- 切换为 CPU 运行：添加`--cpu-only`参数
- 降低模型规模：使用 0.5B 量级的模型（如 Qwen1.5-0.5B-Chat）
- 清理 GPU 缓存：脚本中已内置`_gc()`函数自动清理

### 3. 模型下载速度慢

- 确保网络通畅，可切换国内源（如阿里云镜像）
- 断点续传：`from_pretrained`中已设置`resume_download=True`，支持断点续传

### 4. Web 界面无法访问

- 检查端口是否被占用：修改`--server-port`参数
- 允许局域网访问：添加`--server-name 0.0.0.0`
- 防火墙放行对应端口

## 注意事项

1. 模型使用需遵守阿里云 Qwen 系列模型的许可协议
2. 禁止生成 / 传播有害内容（仇恨言论、暴力、色情等）
3. 不同版本 Qwen 模型的 prompt 格式略有差异，脚本已适配对应格式
4. 建议在虚拟环境中运行，避免依赖冲突



