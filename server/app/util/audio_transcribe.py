import os
from os import path
import uuid
import whisper
from fastapi import UploadFile, HTTPException

model = whisper.load_model("tiny")

def temppath(suffix):
    return path.join(path.dirname(path.abspath(__file__)), '../../../temp', suffix)


async def transcribe_audio(file: UploadFile) -> str:
    # 检查是否为wav格式
    if not file.content_type or not file.content_type.startswith('audio/wav'):
        raise HTTPException(status_code=400, detail="请上传wav格式的音频文件")
    
    # 保存上传的音频文件
    audio_bytes = await file.read()
    save_path = temppath(f"{uuid.uuid4()}.wav")
    os.makedirs(path.dirname(save_path), exist_ok=True)
    with open(save_path, "wb") as f:
        f.write(audio_bytes)
    
    # 使用whisper进行转换
    result = model.transcribe(save_path, language="zh")

    # 删除临时文件
    os.remove(save_path)
    
    return str(result["text"])