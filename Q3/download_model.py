from modelscope import snapshot_download

model_dir = snapshot_download(
    "qwen/Qwen3-4B",
    cache_dir="./"
)

print("下载成功！路径：", model_dir)