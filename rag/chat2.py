import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
import torch
import threading
import uvicorn
from datetime import datetime
from . import prescription_recommend
from .common import calc_similarities

def modelpath(path):
    return os.path.join(os.path.dirname(__file__), '../model', path)

model_path = modelpath('Qwen/chat_model')
model_name = "Qwen/Qwen3-8B"

print("加载模型(chat2)")
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True,
    cache_dir=model_path
)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    cache_dir=model_path
)
print("加载完成(chat2)")


def health_suggest(user_input: str, user_symptoms: list[str] | None, pres_ids: list[str]) -> StreamingResponse:
    if user_symptoms:
        user_symptoms_str = str(user_symptoms)
    else:
        user_symptoms_str = '暂无'

    if pres_ids:
        pres_info = [prescription_recommend.id_prescription[i] for i in pres_ids]
        query = f"""
你是一名经验丰富的中医医生，擅长结合处方与病情为病人提供详细的健康建议。
请根据以下推荐的药方，针对用户描述的症状，提供以下内容，不要生成无关语句：
1. 药方对应的主要功效与作用。
2. 服用时的注意事项（饮食禁忌、适用人群等）。
3. 建议的生活方式调整（作息、饮食、运动）。
4. 如有必要，提示病人何时应当去医院复诊。

推荐药方：
<<<<{str(pres_info)}>>>>

用户症状描述：
<<<{user_input}>>>

用户症状识别结果：
<<<{user_symptoms_str}>>>

请用专业、易懂的语言给出建议。
"""
    else:
        query = f"""
你是一名经验丰富的中医医生，擅长通过病情为病人提供详细的健康建议。
针对用户描述的症状，提供以下内容，不要生成无关语句：
1. 建议的生活方式调整（作息、饮食、运动）。
2. 如有必要，提示病人何时应当去医院复诊。

如果用户输入不涉及症状，则正常聊天即可
用户输入：
<<<{user_input}>>>

用户症状识别结果：
<<<{user_symptoms_str}>>>

请用专业、易懂的语言给出建议。
"""
    

    print('health prompt: ', query)

    inputs = tokenizer(query, return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True
    )
    generation_kwargs = dict(
        **inputs,
        max_new_tokens=800,
        streamer=streamer
    )
    thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    return StreamingResponse(streamer, media_type="text/plain")


app = FastAPI()

@app.get("/medchart")
def medchart(user_input: str):
   
    prescription_ids = calc_similarities(
        prescription_recommend.id_embedding,
        prescription_recommend.get_embedding(user_input)
    )
    top_k = sorted(prescription_ids, key=lambda x: x[1], reverse=True)[:2]
    pres_info = [prescription_recommend.id_prescription[i[0]] for i in top_k]

    today_date = datetime.now().strftime("%Y-%m-%d")

    
    query = f"""
你是一名经验丰富的中医医生，现在需要根据病人的主诉和症状信息，填写一份《智脉知方电子病历》，每个字段简洁精炼即可，不必多写。
按照以下结构化模板生成，

智脉脾胃
智脉知方电子病历

姓名：
性别：
年龄：

就诊时间：{today_date}           初诊/复诊：（请判断填写“初诊”或“复诊”）
联系电话：
家庭地址：
主诉：<<<{user_input}>>>
现病史：（根据用户输入扩写）
既往史：（如果未提及，填写“无明显既往史”）
过敏史：（如果未提及，填写“无”）
诊断：（根据用户输入的症状，给出中医诊断）
处方及用法用量：{str(pres_info)}（按中药书写格式说明用法，例如“水煎服，日三服（ ）”）
医嘱建议：（结合处方和症状给出注意事项、饮食建议、复诊时间等）

医师签字：智能辅助生成
"""

    
    inputs = tokenizer(query, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=800)
    # result_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    gen_tokens = outputs[0][len(inputs["input_ids"][0]):]
    result_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)

    print(result_text)
    return {"medchart": result_text}

if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8010)