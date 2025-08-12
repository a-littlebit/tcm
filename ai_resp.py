from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
import torch
import threading
import uvicorn

local_model_path = "/home/tx/hit/Qwen/chat_model"
model_name = "Qwen/Qwen3-8B"

print("加载模型")
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True,
    cache_dir=local_model_path
)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    cache_dir=local_model_path
)
print("加载完成")

app = FastAPI()

@app.get("/chat")
def chat_stream(query: str):

    inputs = tokenizer(query, return_tensors="pt").to(model.device)


    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True
    )

    generation_kwargs = dict(
        **inputs,
        max_new_tokens=200,
        streamer=streamer
    )
    thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    return StreamingResponse(streamer, media_type="text/plain")


if __name__ == "__main__":

    uvicorn.run(app, host="0.0.0.0", port=8010)

