from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer,AutoModel
import torch
import threading
import uvicorn
from . import prescription_recommend
local_model_path = "/home/tx/hit/Qwen/chat_model"
chat_model_name = "Qwen/Qwen3-8B"

print("加载模型")
# chat_tokenizer = AutoTokenizer.from_pretrained(
#     chat_model_name,
#     trust_remote_code=True,
#     cache_dir=local_model_path
# )
# chat_model = AutoModelForCausalLM.from_pretrained(
#     chat_model_name,
#     trust_remote_code=True,
#     device_map="auto",
#     cache_dir=local_model_path
# )

# emb_model_name = '/home/tx/hit/embedding/qwenembedding'
# emb_tokenizer = AutoTokenizer.from_pretrained(emb_model_name)
# emb_model = AutoModel.from_pretrained(
#     emb_model_name, 
#     torch_dtype=torch.float16, 
#     device_map="auto"
# )

print("加载完成")



#     messages = [
#         {"role": "user", "content": query}
#     ]

#     # 使用 apply_chat_template 关闭思考过程
#     text = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True,
#         enable_thinking=False  # 关闭思考过程
#     )

#     # 转成模型输入
#     inputs = tokenizer(text, return_tensors="pt").to(model.device)

#     # 创建流式输出
#     streamer = TextIteratorStreamer(
#         tokenizer,
#         skip_prompt=True,
#         skip_special_tokens=True
#     )

#     generation_kwargs = dict(
#         **inputs,
#         max_new_tokens=800,
#         streamer=streamer
#     )

#     thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
#     thread.start()

#     return StreamingResponse(streamer, media_type="text/plain")


# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8010)
