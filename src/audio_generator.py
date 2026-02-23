"""
合成音频生成模块
用于演示和训练数据生成
"""

import numpy as np


def generate_synthetic_audio(emotion: str, pet_type: str = 'cat',
                             duration: float = 2.0, sample_rate: int = 16000,
                             randomize: bool = True) -> np.ndarray:
    """
    生成模拟的宠物叫声音频

    Args:
        emotion: 情绪类型
        pet_type: 宠物类型 ('cat' 或 'dog')
        duration: 持续时间（秒）
        sample_rate: 采样率
        randomize: 是否添加随机变化（训练数据用）

    Returns:
        np.ndarray: 模拟音频（float32，归一化）
    """
    t = np.linspace(0, duration, int(sample_rate * duration))

    freq_var = np.random.uniform(0.8, 1.2) if randomize else 1.0
    amp_var = np.random.uniform(0.7, 1.0) if randomize else 1.0
    decay_var = np.random.uniform(0.8, 1.2) if randomize else 1.0

    if pet_type == 'cat':
        audio = _generate_cat_audio(t, emotion, sample_rate, freq_var, decay_var)
    else:
        audio = _generate_dog_audio(t, emotion, sample_rate, duration, freq_var, decay_var)

    audio += 0.05 * np.random.randn(len(audio))
    audio = audio * amp_var / (np.max(np.abs(audio)) + 1e-8)

    return audio.astype(np.float32)


def _generate_cat_audio(t, emotion, sample_rate, freq_var, decay_var):
    if emotion == 'meow':
        freq = (600 + 200 * np.sin(2 * np.pi * 2 * t)) * freq_var
        return np.sin(2 * np.pi * freq * t) * np.exp(-t * 1.5 * decay_var)
    elif emotion == 'purr':
        return 0.5 * np.sin(2 * np.pi * 25 * freq_var * t) + 0.3 * np.sin(2 * np.pi * 50 * freq_var * t)
    elif emotion == 'hungry':
        period = int(sample_rate * 0.5 * (1 / decay_var))
        audio = np.zeros_like(t)
        for i in range(int(np.random.uniform(3, 5))):
            start = i * period
            end = min(start + period, len(t))
            if end > start:
                seg_t = t[start:end] - t[start]
                audio[start:end] = np.sin(2 * np.pi * 700 * freq_var * seg_t) * np.exp(-seg_t * 3)
        return audio
    elif emotion == 'hiss':
        audio = np.random.randn(len(t)) * 0.5
        return np.diff(np.append([0], audio))
    elif emotion == 'yowl':
        freq = 800 + 300 * np.sin(2 * np.pi * 1.5 * t)
        return np.sin(2 * np.pi * freq * freq_var * t)
    elif emotion == 'trill':
        freq = 600 + 400 * np.sin(2 * np.pi * 8 * t)
        return np.sin(2 * np.pi * freq * freq_var * t) * np.exp(-t * 2 * decay_var)
    elif emotion == 'chirp':
        return np.sin(2 * np.pi * 1500 * freq_var * t) * np.exp(-t * 5 * decay_var)
    else:
        return np.sin(2 * np.pi * 500 * freq_var * t) * np.exp(-t * 2 * decay_var)


def _generate_dog_audio(t, emotion, sample_rate, duration, freq_var, decay_var):
    if emotion == 'bark_alert':
        audio = np.zeros_like(t)
        for i in range(int(np.random.uniform(2, 4))):
            start = int(i * 0.4 * sample_rate)
            end = int(start + 0.2 * sample_rate)
            if end < len(audio):
                seg_t = np.linspace(0, 0.2, end - start)
                audio[start:end] = np.sin(2 * np.pi * 400 * freq_var * seg_t) * np.exp(-seg_t * 10)
        return audio
    elif emotion == 'bark_excited':
        audio = np.zeros_like(t)
        for i in range(int(np.random.uniform(4, 6))):
            start = int(i * 0.3 * sample_rate)
            end = int(start + 0.15 * sample_rate)
            if end < len(audio):
                seg_t = np.linspace(0, 0.15, end - start)
                audio[start:end] = np.sin(2 * np.pi * 500 * freq_var * seg_t) * np.exp(-seg_t * 8)
        return audio
    elif emotion == 'whine':
        freq = (200 + 100 * t / duration) * freq_var
        return np.sin(2 * np.pi * freq * t) * 0.5
    elif emotion == 'growl':
        return 0.8 * np.sin(2 * np.pi * 100 * freq_var * t) + 0.2 * np.random.randn(len(t))
    elif emotion == 'howl':
        freq = 300 + 200 * np.sin(2 * np.pi * 0.5 * t)
        return np.sin(2 * np.pi * freq * freq_var * t)
    elif emotion == 'playful':
        audio = np.zeros_like(t)
        for i in range(int(np.random.uniform(3, 5))):
            start = int(i * 0.35 * sample_rate)
            end = int(start + 0.2 * sample_rate)
            if end < len(audio):
                seg_t = np.linspace(0, 0.2, end - start)
                freq = 450 + 100 * np.sin(2 * np.pi * 5 * seg_t)
                audio[start:end] = np.sin(2 * np.pi * freq * freq_var * seg_t) * np.exp(-seg_t * 4)
        return audio
    elif emotion == 'hungry':
        audio = np.zeros_like(t)
        for i in range(int(np.random.uniform(2, 4))):
            start = int(i * 0.6 * sample_rate)
            end = int(start + 0.4 * sample_rate)
            if end < len(audio):
                seg_t = np.linspace(0, 0.4, end - start)
                audio[start:end] = np.sin(2 * np.pi * 350 * freq_var * seg_t) * np.exp(-seg_t * 2)
        return audio
    elif emotion == 'pain':
        freq = 600 + 200 * np.sin(2 * np.pi * 3 * t)
        return np.sin(2 * np.pi * freq * freq_var * t) * np.exp(-t * 0.5 * decay_var)
    else:
        return np.sin(2 * np.pi * 350 * freq_var * t) * np.exp(-t * 1.5 * decay_var)
