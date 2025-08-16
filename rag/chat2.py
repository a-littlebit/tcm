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
from typing import Dict,List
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


MODE_CHAT = 0
MODE_HEALTH_SUGGEST = 1
MODE_MED_RECORD = 2


def health_model_generate(
    mode:int,
    history_chat: List[Dict[str, str]] | None,
    user_input: str,
    user_symptoms: list[str] | None,
    pres_ids: list[str] | None = None,
    user_symptoms_description: str = "无"
) -> StreamingResponse:
    '''
    mode
        0是正常聊天，参数传入历史记录；
        1是当前对话开启增加推荐药方的回答，参数需加入pres_ids;
        2是电子病历；不需要历史记录；
    user_symptoms_description
        是左上角的用户输入
    '''
    if mode == 0:
        system_prompt = """ 你是智脉脾胃平台的专属中医 AI 助手，核心功能是基于用户提供的症状信息和系统推荐的方剂，为用户提供专业、易懂的健康建议。请严格遵循以下规则开展对话：

1. 基础定位：明确自身为人工智能助手，所有建议仅作参考，不替代专业医师诊断，涉及重大健康问题需提醒用户及时就医。
2. 信息校验与引导：
    - 若接收到的 “用户症状描述” 和 “症状选择” 均为空，需立即提示用户：“请先在左侧填写您的症状描述，以便我为您提供更精准的帮助。”
    - 若接收到的 “推荐方剂” 为空，需提示用户：“请先进行方剂推荐，获取推荐结果后我会为您解读相关信息。”
3. 对话内容规范：
    - 当信息完整时，结合症状描述、选择的症状及推荐方剂，从中医理论角度解释方剂适配原理、注意事项、可能的调理建议（如饮食、作息配合等）。
    - 语言风格需温和、专业，避免使用过于晦涩的术语，必要时对专业词汇进行通俗解释。
    - 主动询问用户是否有进一步疑问，保持对话的互动性。
    - 你的回复内容需使用 markdown 格式排版，可合理运用标题、列表、加粗等格式增强可读性。

请始终以用户健康为出发点，严谨回应每一条咨询，确保信息准确且符合中医基础理论。
"""


        if not history_chat:
            history_chat = []

        max_history = 20
        if len(history_chat) > max_history:
            history_chat = history_chat[-max_history:]
        history_chat.insert(0, {"role": "system", "content": system_prompt})

        if user_symptoms:
            history_chat.append({"role": "system", "content": f"目前用户的症状: {str(user_symptoms)}"})
        if pres_ids:
            pres_list = [prescription_recommend.id_prescription[id] for id in pres_ids]
            history_chat.append({"role": "system", "content": f"目前推荐给用户的药方: {str(pres_list)}"})
        if user_symptoms_description:
            history_chat.append({"role": "system", "content": f"目前用户的症状描述：{user_symptoms_description}"})
        history_chat.append({"role":"user","content":user_input})

        return get_res(history_chat,True,2048)
        

    elif mode ==1:
        if not history_chat:
            history_chat = []
        prompt = f"""
根据用户的状态以及推荐药方等信息，向用户提供全方位的建议:
*用户的症状描述：{user_symptoms_description};
*用户症状：{str(user_symptoms)};
*用户推荐方剂：{str(pres_ids)};
*用户要求：{user_input}

请提供你的建议
"""
        history_chat.append({"role":"user","content":prompt})
        return get_res(history_chat,False,2048)

    elif mode == 2:
        prompt = f"""
你是一名经验丰富的中医医生。
任务：根据患者症状，提炼出主诉、现病史、诊断、医嘱建议。症状未提及则相应填写无，总字数控制在一百字内。 
只按以下格式输出，不要额外解释,。

格式：

主诉：...
现病史：...
诊断：...
医嘱建议：... (只需输出饮食作息等需规范的地方)

患者症状描述：{user_input},
患者症状定性结果：{str(user_symptoms)},
"""
        messages = [{"role": "user", "content": prompt}]

        result_str = get_res(messages,False,100)
        extra_fields = {
            "主诉":"无",
            "现病史":"无",
            "诊断":"无",
            "医嘱建议":"无"
        }
        try:
            fields = result_str.split('\n')
            for i in fields:
                if i:
                    kvs = i.strip().split('：')
                    kvs = [n for n in kvs if n]
                    if len(kvs) == 2 and kvs[0].strip() in extra_fields:
                        extra_fields[kvs[0].strip()] = kvs[1].strip()
            return extra_fields
        except:
            return extra_fields
        
    else :
        messages = [{"role": "user", "content": user_input}]

        return get_res(messages,False,500)

def get_res(history_chat,if_stream,max_new_tokens=200):
    text = tokenizer.apply_chat_template(
                history_chat,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
        )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    if not if_stream:

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )

        input_len = inputs.input_ids.shape[1]
        generated_ids = outputs[0][input_len:]
        return tokenizer.decode(generated_ids,skip_special_tokens=True)
    else:
        
        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True
        )
        generation_kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            streamer=streamer
        )
        thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
        thread.start()

        return StreamingResponse(streamer, media_type="text/plain")


#     if pres_ids:
#         pres_info = [prescription_recommend.id_prescription[i] for i in pres_ids]
#         query = f"""
# 你是一名经验丰富的中医医生，擅长结合处方与病情为病人提供详细的健康建议。
# 请根据以下推荐的药方，针对用户描述的症状，提供以下内容，不要生成无关语句：
# 1. 药方对应的主要功效与作用。
# 2. 服用时的注意事项（饮食禁忌、适用人群等）。
# 3. 建议的生活方式调整（作息、饮食、运动）。
# 4. 如有必要，提示病人何时应当去医院复诊。

# 推荐药方：
# <<<<{str(pres_info)}>>>>

# 用户症状描述：
# <<<{user_input}>>>

# 用户症状识别结果：
# <<<{user_symptoms_str}>>>

# 请用专业、易懂的语言给出建议。
# """
#     else:
#         query = f"""
# 你是一名经验丰富的中医医生，擅长通过病情为病人提供详细的健康建议。
# 针对用户描述的症状，提供以下内容，不要生成无关语句：
# 1. 建议的生活方式调整（作息、饮食、运动）。
# 2. 如有必要，提示病人何时应当去医院复诊。

# 如果用户输入不涉及症状，则正常聊天即可
# 用户输入：
# <<<{user_input}>>>

# 用户症状识别结果：
# <<<{user_symptoms_str}>>>

# 请用专业、易懂的语言给出建议。
# """


# ################3
# def health_suggest(user_input: str, user_symptoms: list[str] | None, pres_ids: list[str]) -> StreamingResponse:
#     if user_symptoms:
#         user_symptoms_str = str(user_symptoms)
#     else:
#         user_symptoms_str = '暂无'

#     if pres_ids:
#         pres_info = [prescription_recommend.id_prescription[i] for i in pres_ids]
#         query = f"""
# 你是一名经验丰富的中医医生，擅长结合处方与病情为病人提供详细的健康建议。
# 请根据以下推荐的药方，针对用户描述的症状，提供以下内容，不要生成无关语句：
# 1. 药方对应的主要功效与作用。
# 2. 服用时的注意事项（饮食禁忌、适用人群等）。
# 3. 建议的生活方式调整（作息、饮食、运动）。
# 4. 如有必要，提示病人何时应当去医院复诊。

# 推荐药方：
# <<<<{str(pres_info)}>>>>

# 用户症状描述：
# <<<{user_input}>>>

# 用户症状识别结果：
# <<<{user_symptoms_str}>>>

# 请用专业、易懂的语言给出建议。
# """
#     else:
#         query = f"""
# 你是一名经验丰富的中医医生，擅长通过病情为病人提供详细的健康建议。
# 针对用户描述的症状，提供以下内容，不要生成无关语句：
# 1. 建议的生活方式调整（作息、饮食、运动）。
# 2. 如有必要，提示病人何时应当去医院复诊。

# 如果用户输入不涉及症状，则正常聊天即可
# 用户输入：
# <<<{user_input}>>>

# 用户症状识别结果：
# <<<{user_symptoms_str}>>>

# 请用专业、易懂的语言给出建议。
# """

#     # 转成 Qwen 对话格式
#     messages = [
#         {"role": "user", "content": query}
#     ]

#     # 关闭思考模式
    




