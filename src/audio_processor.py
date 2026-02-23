"""
音频采集和预处理模块
负责从麦克风或文件采集音频，并进行预处理
"""

import numpy as np
import threading
import queue
import time
from typing import Optional, Callable, Tuple
import wave

try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False
    print("Warning: pyaudio not available. Install it for real-time audio.")

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import AUDIO_CONFIG, DETECTION_CONFIG


class AudioProcessor:
    """音频处理器类"""
    
    def __init__(self, sample_rate: int = None, channels: int = None):
        """
        初始化音频处理器
        
        Args:
            sample_rate: 采样率，默认使用配置文件中的值
            channels: 声道数，默认使用配置文件中的值
        """
        self.sample_rate = sample_rate or AUDIO_CONFIG['sample_rate']
        self.channels = channels or AUDIO_CONFIG['channels']
        self.chunk_size = AUDIO_CONFIG['chunk_size']
        
        self.is_recording = False
        self.audio_queue = queue.Queue()
        self.recording_thread = None
        
        if PYAUDIO_AVAILABLE:
            self.pyaudio = pyaudio.PyAudio()
        else:
            self.pyaudio = None
    
    def record_audio(self, duration: float = None) -> np.ndarray:
        """
        录制指定时长的音频
        
        Args:
            duration: 录音时长（秒），默认使用配置文件中的值
            
        Returns:
            np.ndarray: 音频数据
        """
        if not PYAUDIO_AVAILABLE:
            raise RuntimeError("pyaudio not available. Please install it first.")
        
        duration = duration or AUDIO_CONFIG['record_seconds']
        
        stream = self.pyaudio.open(
            format=pyaudio.paInt16,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )
        
        print(f"🎙️ 开始录音 ({duration}秒)...")
        
        frames = []
        num_chunks = int(self.sample_rate / self.chunk_size * duration)
        
        for _ in range(num_chunks):
            data = stream.read(self.chunk_size, exception_on_overflow=False)
            frames.append(data)
        
        stream.stop_stream()
        stream.close()
        
        print("✅ 录音完成！")
        
        # 转换为numpy数组
        audio_data = np.frombuffer(b''.join(frames), dtype=np.int16)
        audio_data = audio_data.astype(np.float32) / 32768.0  # 归一化
        
        return audio_data
    
    def start_realtime_recording(self, callback: Callable[[np.ndarray], None]):
        """
        开始实时录音
        
        Args:
            callback: 处理音频数据的回调函数
        """
        if not PYAUDIO_AVAILABLE:
            raise RuntimeError("pyaudio not available. Please install it first.")
        
        self.is_recording = True
        self.recording_thread = threading.Thread(
            target=self._recording_loop,
            args=(callback,)
        )
        self.recording_thread.start()
        print("🎙️ 实时录音已启动...")
    
    def stop_realtime_recording(self):
        """停止实时录音"""
        self.is_recording = False
        if self.recording_thread:
            self.recording_thread.join()
        print("⏹️ 实时录音已停止")
    
    def _recording_loop(self, callback: Callable[[np.ndarray], None]):
        """实时录音循环"""
        stream = self.pyaudio.open(
            format=pyaudio.paInt16,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )
        
        buffer = []
        buffer_duration = 0
        min_duration = DETECTION_CONFIG['min_duration']
        max_duration = DETECTION_CONFIG['max_duration']
        silence_threshold = DETECTION_CONFIG['silence_threshold']
        
        silence_count = 0
        is_sound_detected = False
        
        while self.is_recording:
            try:
                data = stream.read(self.chunk_size, exception_on_overflow=False)
                audio_chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                
                # 计算音量
                rms = np.sqrt(np.mean(audio_chunk ** 2))
                
                if rms > silence_threshold:
                    # 检测到声音
                    is_sound_detected = True
                    silence_count = 0
                    buffer.append(audio_chunk)
                    buffer_duration += len(audio_chunk) / self.sample_rate
                elif is_sound_detected:
                    # 静音计数
                    silence_count += 1
                    buffer.append(audio_chunk)
                    buffer_duration += len(audio_chunk) / self.sample_rate
                    
                    # 连续静音超过阈值，认为声音结束
                    if silence_count > 10 and buffer_duration >= min_duration:
                        audio_data = np.concatenate(buffer)
                        callback(audio_data)
                        buffer = []
                        buffer_duration = 0
                        is_sound_detected = False
                        silence_count = 0
                
                # 超过最大时长，强制处理
                if buffer_duration >= max_duration:
                    audio_data = np.concatenate(buffer)
                    callback(audio_data)
                    buffer = []
                    buffer_duration = 0
                    is_sound_detected = False
                    silence_count = 0
                    
            except Exception as e:
                print(f"录音错误: {e}")
                continue
        
        stream.stop_stream()
        stream.close()
    
    def load_audio_file(self, file_path: str) -> Tuple[np.ndarray, int]:
        """
        从文件加载音频
        
        Args:
            file_path: 音频文件路径
            
        Returns:
            Tuple[np.ndarray, int]: 音频数据和采样率
        """
        if SOUNDFILE_AVAILABLE:
            audio_data, sr = sf.read(file_path)
        else:
            # 使用wave模块读取WAV文件
            with wave.open(file_path, 'rb') as wf:
                sr = wf.getframerate()
                n_frames = wf.getnframes()
                audio_bytes = wf.readframes(n_frames)
                audio_data = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        
        # 如果采样率不匹配，进行重采样
        if sr != self.sample_rate:
            audio_data = self._resample(audio_data, sr, self.sample_rate)
        
        # 转为单声道
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)
        
        return audio_data, self.sample_rate
    
    def _resample(self, audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """
        重采样音频
        
        Args:
            audio: 原始音频
            orig_sr: 原始采样率
            target_sr: 目标采样率
            
        Returns:
            np.ndarray: 重采样后的音频
        """
        if orig_sr == target_sr:
            return audio
        
        # 简单的线性插值重采样
        duration = len(audio) / orig_sr
        target_length = int(duration * target_sr)
        
        indices = np.linspace(0, len(audio) - 1, target_length)
        resampled = np.interp(indices, np.arange(len(audio)), audio)
        
        return resampled.astype(np.float32)
    
    def preprocess_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        音频预处理
        
        Args:
            audio: 原始音频数据
            
        Returns:
            np.ndarray: 预处理后的音频
        """
        # 去除直流分量
        audio = audio - np.mean(audio)
        
        # 归一化
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val
        
        # 预加重滤波
        pre_emphasis = 0.97
        audio = np.append(audio[0], audio[1:] - pre_emphasis * audio[:-1])
        
        return audio
    
    def save_audio(self, audio: np.ndarray, file_path: str):
        """
        保存音频到文件
        
        Args:
            audio: 音频数据
            file_path: 保存路径
        """
        if SOUNDFILE_AVAILABLE:
            sf.write(file_path, audio, self.sample_rate)
        else:
            # 使用wave模块保存
            audio_int16 = (audio * 32767).astype(np.int16)
            with wave.open(file_path, 'wb') as wf:
                wf.setnchannels(self.channels)
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(self.sample_rate)
                wf.writeframes(audio_int16.tobytes())
        
        print(f"💾 音频已保存到: {file_path}")
    
    def detect_sound_events(self, audio: np.ndarray, 
                           threshold: float = None) -> list:
        """
        检测音频中的声音事件
        
        Args:
            audio: 音频数据
            threshold: 检测阈值
            
        Returns:
            list: 声音事件列表，每个元素为(开始时间, 结束时间)
        """
        threshold = threshold or DETECTION_CONFIG['silence_threshold']
        
        # 计算短时能量
        frame_length = int(0.025 * self.sample_rate)  # 25ms
        hop_length = int(0.010 * self.sample_rate)    # 10ms
        
        events = []
        is_sound = False
        start_time = 0
        
        for i in range(0, len(audio) - frame_length, hop_length):
            frame = audio[i:i + frame_length]
            energy = np.sqrt(np.mean(frame ** 2))
            
            current_time = i / self.sample_rate
            
            if energy > threshold and not is_sound:
                is_sound = True
                start_time = current_time
            elif energy <= threshold and is_sound:
                is_sound = False
                if current_time - start_time >= DETECTION_CONFIG['min_duration']:
                    events.append((start_time, current_time))
        
        # 处理最后一个事件
        if is_sound:
            end_time = len(audio) / self.sample_rate
            if end_time - start_time >= DETECTION_CONFIG['min_duration']:
                events.append((start_time, end_time))
        
        return events
    
    def __del__(self):
        """清理资源"""
        if self.pyaudio:
            self.pyaudio.terminate()
