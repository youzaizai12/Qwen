from modelscope import snapshot_download

# 下载模型到当前目录下
model_dir = snapshot_download(
    'qwen/Qwen1.5-0.5B-Chat',
    cache_dir='./'  # 这里指定下载到当前运行脚本的目录
)

print("模型下载完成，路径为：", model_dir)