from typing import List
from langchain.tools import tool
from langchain.schema import SystemMessage
from langchain.agents import initialize_agent, AgentType
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
from langchain_community.llms import HuggingFacePipeline

# ===== 1. 加载 Qwen3-8B 模型 =====
local_model_path = "/home/tx/hit/Qwen/chat_model"
model_name = "Qwen/Qwen3-8B"

print("加载模型(chat2)")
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
print("加载完成(chat2)")

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=512,
    temperature=0,
    do_sample=False
)

llm = HuggingFacePipeline(pipeline=pipe)

# ===== 2. 定义工具（单输入版本） =====
@tool("kg_recommend_formulas")
def kg_recommend_formulas(symptoms: str) -> str:
    """
    输入症状，返回推荐的方剂（2-3个）。
    """
    demo = [
        {
            "formula": "小柴胡汤",
            "match_score": 0.86,
            "evidence": "往来寒热、胸胁苦满、心烦、口苦、咽干、目眩",
            "pattern": "少阳证",
            "refs": ["《伤寒论》小柴胡汤条"]
        },
        {
            "formula": "银翘散",
            "match_score": 0.78,
            "evidence": "发热、咽痛、口渴、咳嗽、舌尖红、薄黄苔",
            "pattern": "温病初起(风热)",
            "refs": ["《温病条辨》银翘散"]
        },
        {
            "formula": "麻黄汤",
            "match_score": 0.74,
            "evidence": "恶寒发热、无汗、头身疼痛、喘咳",
            "pattern": "外感风寒表实",
            "refs": ["《伤寒论》麻黄汤"]
        },
    ]
    return str(demo[:3])

tools = [kg_recommend_formulas]

# ===== 3. Agent 提示词 =====
SYSTEM_PROMPT = """你是一个中医助手。
- 当用户输入症状、证候、舌脉、体征等信息时，请调用 `kg_recommend_formulas` 工具检索方剂。
- 工具返回后，结合中医理论给出推荐理由。
- 普通知识问答时，不调用工具，直接回答。
- 输出格式：
【结论】简短总结
【方剂推荐】
1) 名称（匹配分） - 主治/适应证
2) ...
【注意事项】最多三条
"""

# ===== 4. 初始化 Agent =====
agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    agent_kwargs={"system_message": SystemMessage(content=SYSTEM_PROMPT)}
)

# ===== 5. 测试 =====
print("第一次输入begin")
symptoms = "发热两天，咽痛明显，口渴，咳嗽，舌尖微红，苔薄黄"
result = kg_recommend_formulas.run(symptoms)
final_answer = llm(f"根据以下方剂推荐结果，整理成符合用户可读性的答案：{result}")
print("第一次输入end")

print("第2次输入begin")
query_qa = "小柴胡汤的经典出处是哪本书？"
resp2 = agent.run(query_qa)
print("\n==== 普通问答 ====\n", resp2)
print("第2次输入end")