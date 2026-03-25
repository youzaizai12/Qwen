# ① 加载所需要的工具包
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model_path = './qwen/Qwen2.5-0.5B-Instruct'  # 请修改为你的模型实际路径

# ② 加载模型参数和tokenizer
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype="auto",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# ③ 定义提示语 (prompt)
prompt = "简单介绍一下你自己"
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": prompt}
]

# ④ 将提示语messages转换为格式化对话字符串，并转为张量
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)
model_inputs = tokenizer([text], return_tensors="pt").to(device)
print("格式化后的对话文本：")
print(text)

# ⑤ 使用generate()函数生成内容
generated_ids = model.generate(
    model_inputs.input_ids,
    max_new_tokens=512
)
# 只保留模型生成的部分（去掉输入的prompt部分）
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]

# ⑥ 使用tokenizer.batch_decode()对生成的ids进行解码，得到实际内容
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print("\n模型回复：")
print(response)