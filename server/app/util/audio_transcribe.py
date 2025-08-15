import whisper
import numpy as np
from io import BytesIO
from pydub import AudioSegment
from fastapi import UploadFile, HTTPException

model = whisper.load_model("tiny")

def convert_audio_to_ndarray(audio_bytes):
    """将音频二进制数据转换为Whisper兼容的ndarray"""
    try:
        # 使用pydub加载音频（支持多种格式）
        audio = AudioSegment.from_file(BytesIO(audio_bytes))
        
        # 转换为单声道、16kHz采样率（Whisper推荐）
        # audio = audio.set_channels(1).set_frame_rate(16000)
        
        # 转换为ndarray（float32类型，范围[-1.0, 1.0]）
        samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
        return samples / 32768.0  # 16位音频归一化
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"音频格式处理失败: {str(e)}")


async def transcribe_audio(file: UploadFile) -> str:
    # 读取上传的音频二进制数据
    audio_bytes = await file.read()
    
    # 转换为ndarray
    audio_ndarray = convert_audio_to_ndarray(audio_bytes)
    
    # 语音识别
    result = model.transcribe(audio_ndarray, language="zh")
    
    return str(result["text"])