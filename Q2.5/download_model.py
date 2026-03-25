from modelscope import snapshot_download

# 下载模型到当前目录
model_dir = snapshot_download(
    'qwen/Qwen2.5-0.5B-Instruct',  
    cache_dir='./'
)

print("模型下载完成，路径：", model_dir)