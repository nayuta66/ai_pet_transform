"""
音频特征提取模块
从音频信号中提取用于分类的特征
"""

import numpy as np
import librosa
from typing import Dict, Tuple

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import AUDIO_CONFIG, FEATURE_CONFIG


class FeatureExtractor:
    """音频特征提取器"""

    def __init__(self, sample_rate: int = None):
        self.sample_rate = sample_rate or AUDIO_CONFIG['sample_rate']
        self.n_mfcc = FEATURE_CONFIG['n_mfcc']
        self.n_mels = FEATURE_CONFIG['n_mels']
        self.n_fft = FEATURE_CONFIG['n_fft']
        self.hop_length = FEATURE_CONFIG['hop_length']
        self.fmin = FEATURE_CONFIG['fmin']
        self.fmax = FEATURE_CONFIG['fmax']

    def extract_all_features(self, audio: np.ndarray) -> Dict[str, np.ndarray]:
        """提取所有特征"""
        zcr = self.extract_zero_crossing_rate(audio)

        features = {
            'mfcc': self.extract_mfcc(audio),
            'mel_spectrogram': self.extract_mel_spectrogram(audio),
            'spectral_centroid': self.extract_spectral_centroid(audio),
            'spectral_rolloff': self.extract_spectral_rolloff(audio),
            'zero_crossing_rate': zcr,
            'rms': self.extract_rms(audio),
            'pitch': self.extract_pitch(audio),
            'statistics': self._compute_statistics(audio, zcr),
        }

        return features

    def extract_mfcc(self, audio: np.ndarray, n_mfcc: int = None) -> np.ndarray:
        """提取MFCC特征（含一阶和二阶差分）"""
        n_mfcc = n_mfcc or self.n_mfcc

        mfcc = librosa.feature.mfcc(
            y=audio, sr=self.sample_rate, n_mfcc=n_mfcc,
            n_fft=self.n_fft, hop_length=self.hop_length,
            fmin=self.fmin, fmax=self.fmax
        )

        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

        return np.vstack([mfcc, mfcc_delta, mfcc_delta2])

    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """提取Mel频谱图（对数刻度）"""
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=self.sample_rate, n_mels=self.n_mels,
            n_fft=self.n_fft, hop_length=self.hop_length,
            fmin=self.fmin, fmax=self.fmax
        )
        return librosa.power_to_db(mel_spec, ref=np.max)

    def extract_spectral_centroid(self, audio: np.ndarray) -> np.ndarray:
        """提取频谱质心"""
        centroid = librosa.feature.spectral_centroid(
            y=audio, sr=self.sample_rate,
            n_fft=self.n_fft, hop_length=self.hop_length
        )
        return centroid[0]

    def extract_spectral_rolloff(self, audio: np.ndarray,
                                  rolloff_percent: float = 0.85) -> np.ndarray:
        """提取频谱滚降点"""
        rolloff = librosa.feature.spectral_rolloff(
            y=audio, sr=self.sample_rate,
            n_fft=self.n_fft, hop_length=self.hop_length,
            roll_percent=rolloff_percent
        )
        return rolloff[0]

    def extract_zero_crossing_rate(self, audio: np.ndarray) -> np.ndarray:
        """提取过零率"""
        zcr = librosa.feature.zero_crossing_rate(
            audio, frame_length=self.n_fft, hop_length=self.hop_length
        )
        return zcr[0]

    def extract_rms(self, audio: np.ndarray) -> np.ndarray:
        """提取RMS能量"""
        rms = librosa.feature.rms(
            y=audio, frame_length=self.n_fft, hop_length=self.hop_length
        )
        return rms[0]

    def extract_pitch(self, audio: np.ndarray) -> np.ndarray:
        """提取音高（基频），使用librosa pyin"""
        try:
            pitches, _, _ = librosa.pyin(
                audio, fmin=50, fmax=2000,
                sr=self.sample_rate, hop_length=self.hop_length
            )
            return np.nan_to_num(pitches, nan=0.0)
        except Exception:
            num_frames = 1 + (len(audio) - self.n_fft) // self.hop_length
            return np.zeros(max(num_frames, 0))

    def extract_statistics(self, audio: np.ndarray) -> Dict[str, float]:
        """提取统计特征"""
        zcr = self.extract_zero_crossing_rate(audio)
        return self._compute_statistics(audio, zcr)

    def _compute_statistics(self, audio: np.ndarray, zcr: np.ndarray) -> Dict[str, float]:
        """从音频和预计算的过零率计算统计特征"""
        return {
            'mean': float(np.mean(audio)),
            'std': float(np.std(audio)),
            'max': float(np.max(np.abs(audio))),
            'min': float(np.min(audio)),
            'rms': float(np.sqrt(np.mean(audio ** 2))),
            'zcr_mean': float(np.mean(zcr)),
            'energy': float(np.sum(audio ** 2)),
            'duration': float(len(audio) / self.sample_rate),
        }

    def prepare_for_model(self, audio: np.ndarray,
                          target_shape: Tuple[int, int] = (128, 128)) -> np.ndarray:
        """将音频转换为模型输入（归一化Mel频谱图，128x128x1）"""
        mel_spec = self.extract_mel_spectrogram(audio)

        ri = np.linspace(0, mel_spec.shape[0] - 1, target_shape[0])
        rf = np.floor(ri).astype(int)
        rc = np.minimum(rf + 1, mel_spec.shape[0] - 1)
        rw = ri - rf
        tmp = mel_spec[rf] * (1 - rw[:, None]) + mel_spec[rc] * rw[:, None]
        ci = np.linspace(0, tmp.shape[1] - 1, target_shape[1])
        cf = np.floor(ci).astype(int)
        cc = np.minimum(cf + 1, tmp.shape[1] - 1)
        cw = ci - cf
        resized = tmp[:, cf] * (1 - cw[None, :]) + tmp[:, cc] * cw[None, :]

        min_val, max_val = resized.min(), resized.max()
        if max_val > min_val:
            normalized = (resized - min_val) / (max_val - min_val)
        else:
            normalized = np.zeros_like(resized)

        return normalized.reshape(target_shape[0], target_shape[1], 1)
