"""
YAMNet 音频分析模块
使用 Google YAMNet 预训练模型做声音分类，提取结构化音频特征供大模型推理。
当 TensorFlow 不可用时，回退到 librosa 特征分析。
"""

import numpy as np
from typing import Dict, List, Optional

try:
    import tensorflow as tf
    import tensorflow_hub as hub
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

import librosa

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import AUDIO_CONFIG

# YAMNet 中与宠物相关的类别关键词
PET_KEYWORDS = {
    'cat': ['cat', 'meow', 'purr', 'hiss', 'caterwaul'],
    'dog': ['dog', 'bark', 'bow-wow', 'growl', 'whimper', 'howl', 'yip', 'yelp'],
    'animal': ['animal', 'pet', 'domestic'],
}


class YAMNetAnalyzer:
    """基于 YAMNet 的音频分析器"""

    def __init__(self, sample_rate: int = None):
        self.sample_rate = sample_rate or AUDIO_CONFIG['sample_rate']
        self.yamnet_model = None
        self.class_names = None
        self._use_yamnet = TF_AVAILABLE

        if self._use_yamnet:
            try:
                self._load_yamnet()
            except Exception as e:
                print(f"⚠️ YAMNet 加载失败: {e}")
                print("  将使用 librosa 特征分析作为替代")
                self._use_yamnet = False

    def _load_yamnet(self):
        """加载 YAMNet 模型"""
        print("  📦 加载 YAMNet 模型...")
        self.yamnet_model = hub.load('https://tfhub.dev/google/yamnet/1')

        # 加载类别名称
        class_map_path = self.yamnet_model.class_map_path().numpy().decode('utf-8')
        with open(class_map_path, 'r') as f:
            # 跳过标题行
            lines = f.readlines()[1:]
            self.class_names = [line.strip().split(',')[2].strip('"') for line in lines]
        print(f"  ✅ YAMNet 已加载 ({len(self.class_names)} 个声音类别)")

    def analyze(self, audio: np.ndarray) -> Dict:
        """
        分析音频，返回结构化结果。

        Returns:
            Dict: {
                'method': 'yamnet' or 'librosa',
                'top_categories': [...],      # 声音类别（置信度降序）
                'pet_detection': {...},       # 宠物检测结果
                'audio_features': {...},      # 音频特征
                'raw_scores': np.ndarray,     # (仅 yamnet) 原始分数
                'embeddings': np.ndarray,     # (仅 yamnet) 音频嵌入
            }
        """
        if self._use_yamnet:
            return self._analyze_yamnet(audio)
        else:
            return self._analyze_librosa(audio)

    def _analyze_yamnet(self, audio: np.ndarray) -> Dict:
        """使用 YAMNet 分析"""
        # YAMNet 要求 16kHz mono float32
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        waveform = tf.constant(audio)
        scores, embeddings, spectrogram = self.yamnet_model(waveform)
        scores_np = scores.numpy()
        embeddings_np = embeddings.numpy()

        # 取所有帧的平均分数
        mean_scores = scores_np.mean(axis=0)

        # 取 top-10 类别
        top_indices = np.argsort(mean_scores)[::-1][:10]
        top_categories = [
            {'name': self.class_names[i], 'confidence': float(mean_scores[i])}
            for i in top_indices
        ]

        # 宠物检测
        pet_detection = self._detect_pet_type(mean_scores)

        # 音频特征
        audio_features = self._extract_audio_features(audio)

        return {
            'method': 'yamnet',
            'top_categories': top_categories,
            'pet_detection': pet_detection,
            'audio_features': audio_features,
            'raw_scores': scores_np,
            'embeddings': embeddings_np,
        }

    def _detect_pet_type(self, mean_scores: np.ndarray) -> Dict:
        """从 YAMNet 分数中检测宠物类型"""
        cat_score = 0.0
        dog_score = 0.0
        cat_matches = []
        dog_matches = []

        for i, name in enumerate(self.class_names):
            name_lower = name.lower()
            for kw in PET_KEYWORDS['cat']:
                if kw in name_lower:
                    cat_score = max(cat_score, mean_scores[i])
                    if mean_scores[i] > 0.05:
                        cat_matches.append({'name': name, 'score': float(mean_scores[i])})
            for kw in PET_KEYWORDS['dog']:
                if kw in name_lower:
                    dog_score = max(dog_score, mean_scores[i])
                    if mean_scores[i] > 0.05:
                        dog_matches.append({'name': name, 'score': float(mean_scores[i])})

        if cat_score > dog_score and cat_score > 0.1:
            pet_type = 'cat'
        elif dog_score > cat_score and dog_score > 0.1:
            pet_type = 'dog'
        else:
            pet_type = 'unknown'

        return {
            'pet_type': pet_type,
            'cat_score': float(cat_score),
            'dog_score': float(dog_score),
            'cat_matches': sorted(cat_matches, key=lambda x: x['score'], reverse=True),
            'dog_matches': sorted(dog_matches, key=lambda x: x['score'], reverse=True),
        }

    def _analyze_librosa(self, audio: np.ndarray) -> Dict:
        """使用 librosa 特征分析（YAMNet 不可用时的回退方案）"""
        audio_features = self._extract_audio_features(audio)

        # 基于特征的粗略分类
        energy = audio_features['energy_mean']
        zcr = audio_features['zcr_mean']
        pitch = audio_features['pitch_mean']
        spectral_centroid = audio_features['spectral_centroid_mean']

        categories = []
        if pitch > 400:
            categories.append({'name': 'High-pitched sound', 'confidence': 0.6})
        if energy > 0.1 and zcr > 0.1:
            categories.append({'name': 'Noisy/Hiss-like', 'confidence': 0.5})
        if pitch > 200 and pitch < 1000:
            categories.append({'name': 'Animal vocalization', 'confidence': 0.5})
        if spectral_centroid > 2000:
            categories.append({'name': 'High-frequency sound', 'confidence': 0.4})
        if not categories:
            categories.append({'name': 'Unknown sound', 'confidence': 0.3})

        return {
            'method': 'librosa',
            'top_categories': categories,
            'pet_detection': {
                'pet_type': 'unknown',
                'cat_score': 0.0,
                'dog_score': 0.0,
                'cat_matches': [],
                'dog_matches': [],
            },
            'audio_features': audio_features,
        }

    def _extract_audio_features(self, audio: np.ndarray) -> Dict:
        """提取结构化音频特征（供大模型理解）"""
        sr = self.sample_rate
        duration = len(audio) / sr

        # 能量
        rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]

        # 过零率
        zcr = librosa.feature.zero_crossing_rate(audio, frame_length=2048, hop_length=512)[0]

        # 频谱质心
        centroid = librosa.feature.spectral_centroid(y=audio, sr=sr, hop_length=512)[0]

        # 音高
        try:
            pitches, _, _ = librosa.pyin(audio, fmin=50, fmax=2000, sr=sr, hop_length=512)
            pitches = np.nan_to_num(pitches, nan=0.0)
            voiced_pitches = pitches[pitches > 0]
        except Exception:
            pitches = np.zeros(1)
            voiced_pitches = np.zeros(1)

        # 音高趋势
        if len(voiced_pitches) >= 2:
            first_half = np.mean(voiced_pitches[:len(voiced_pitches)//2])
            second_half = np.mean(voiced_pitches[len(voiced_pitches)//2:])
            if second_half > first_half * 1.1:
                pitch_trend = 'rising'
            elif second_half < first_half * 0.9:
                pitch_trend = 'falling'
            else:
                pitch_trend = 'stable'
        else:
            pitch_trend = 'unknown'

        # 重复模式检测（通过自相关）
        repeat_count = self._detect_repeats(rms)

        # 能量描述
        energy_mean = float(np.mean(rms))
        if energy_mean > 0.15:
            energy_level = 'high'
        elif energy_mean > 0.05:
            energy_level = 'medium'
        else:
            energy_level = 'low'

        # 频率范围描述
        centroid_mean = float(np.mean(centroid))
        if centroid_mean > 3000:
            freq_range = 'high'
        elif centroid_mean > 1000:
            freq_range = 'mid-high'
        elif centroid_mean > 500:
            freq_range = 'mid'
        else:
            freq_range = 'low'

        return {
            'duration': round(duration, 2),
            'energy_mean': round(energy_mean, 4),
            'energy_max': round(float(np.max(rms)), 4),
            'energy_level': energy_level,
            'zcr_mean': round(float(np.mean(zcr)), 4),
            'spectral_centroid_mean': round(centroid_mean, 1),
            'frequency_range': freq_range,
            'pitch_mean': round(float(np.mean(voiced_pitches)) if len(voiced_pitches) > 0 else 0, 1),
            'pitch_max': round(float(np.max(voiced_pitches)) if len(voiced_pitches) > 0 else 0, 1),
            'pitch_trend': pitch_trend,
            'repeat_count': repeat_count,
        }

    def _detect_repeats(self, rms: np.ndarray) -> int:
        """通过能量包络检测重复叫声次数"""
        threshold = np.mean(rms) * 1.5
        is_above = rms > threshold

        count = 0
        in_peak = False
        for val in is_above:
            if val and not in_peak:
                count += 1
                in_peak = True
            elif not val:
                in_peak = False

        return count

    @property
    def is_yamnet_available(self) -> bool:
        return self._use_yamnet
