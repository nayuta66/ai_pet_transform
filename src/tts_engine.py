"""
语音合成引擎
将翻译后的文本转换为语音输出
"""

import os
import subprocess
import tempfile
import uuid
from typing import Optional
import threading

try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False
    print("Warning: gTTS not available. Install it for Google TTS.")

try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False
    print("Warning: pyttsx3 not available. Install it for offline TTS.")

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

try:
    import playsound
    PLAYSOUND_AVAILABLE = True
except ImportError:
    PLAYSOUND_AVAILABLE = False

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TTS_CONFIG


class TTSEngine:
    """语音合成引擎"""
    
    def __init__(self, engine: str = None, language: str = None):
        """
        初始化TTS引擎
        
        Args:
            engine: TTS引擎类型，'gtts' 或 'pyttsx3'
            language: 语言代码，如 'zh-CN'
        """
        self.engine_type = engine or TTS_CONFIG['engine']
        self.language = language or TTS_CONFIG['language']
        self.slow = TTS_CONFIG['slow']
        
        # 初始化pyttsx3引擎
        self._pyttsx3_engine = None
        if self.engine_type == 'pyttsx3' and PYTTSX3_AVAILABLE:
            self._init_pyttsx3()
        
        # 初始化pygame用于播放
        if PYGAME_AVAILABLE:
            try:
                pygame.mixer.init()
            except Exception:
                pass
        
        # 临时文件目录
        self.temp_dir = tempfile.mkdtemp()
    
    def _init_pyttsx3(self):
        """初始化pyttsx3引擎"""
        try:
            self._pyttsx3_engine = pyttsx3.init()
            
            # 设置语音属性
            self._pyttsx3_engine.setProperty('rate', 150)  # 语速
            self._pyttsx3_engine.setProperty('volume', 0.9)  # 音量
            
            # 尝试设置中文语音
            voices = self._pyttsx3_engine.getProperty('voices')
            for voice in voices:
                if 'chinese' in voice.name.lower() or 'zh' in voice.id.lower():
                    self._pyttsx3_engine.setProperty('voice', voice.id)
                    break
                    
        except Exception as e:
            print(f"pyttsx3初始化失败: {e}")
            self._pyttsx3_engine = None
    
    def speak(self, text: str, blocking: bool = True):
        """
        将文本转为语音并播放
        
        Args:
            text: 要播放的文本
            blocking: 是否阻塞等待播放完成
        """
        if not text:
            return
        
        print(f"🔊 播放: {text}")
        
        if blocking:
            self._speak_blocking(text)
        else:
            thread = threading.Thread(target=self._speak_blocking, args=(text,))
            thread.start()
    
    def _speak_blocking(self, text: str):
        """阻塞式语音播放"""
        if self.engine_type == 'gtts' and GTTS_AVAILABLE:
            self._speak_gtts(text)
        elif self.engine_type == 'pyttsx3' and self._pyttsx3_engine:
            self._speak_pyttsx3(text)
        elif GTTS_AVAILABLE:
            # 降级到gtts
            self._speak_gtts(text)
        elif PYTTSX3_AVAILABLE:
            # 降级到pyttsx3
            if not self._pyttsx3_engine:
                self._init_pyttsx3()
            if self._pyttsx3_engine:
                self._speak_pyttsx3(text)
        else:
            print("⚠️ 没有可用的TTS引擎，仅显示文本")
    
    def _speak_gtts(self, text: str):
        """使用Google TTS播放"""
        try:
            # 生成语音文件
            tts = gTTS(text=text, lang=self.language[:2], slow=self.slow)
            
            temp_file = os.path.join(self.temp_dir, f"tts_{uuid.uuid4().hex[:8]}.mp3")
            tts.save(temp_file)
            
            # 播放
            self._play_audio(temp_file)
            
            # 清理
            try:
                os.remove(temp_file)
            except Exception:
                pass
                
        except Exception as e:
            print(f"gTTS错误: {e}")
    
    def _speak_pyttsx3(self, text: str):
        """使用pyttsx3播放"""
        try:
            self._pyttsx3_engine.say(text)
            self._pyttsx3_engine.runAndWait()
        except Exception as e:
            print(f"pyttsx3错误: {e}")
    
    def _play_audio(self, file_path: str):
        """播放音频文件"""
        if PYGAME_AVAILABLE:
            try:
                pygame.mixer.music.load(file_path)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    pygame.time.wait(100)
                return
            except Exception:
                pass
        
        if PLAYSOUND_AVAILABLE:
            try:
                playsound.playsound(file_path)
                return
            except Exception:
                pass
        
        import platform
        system = platform.system()

        try:
            if system == 'Darwin':
                subprocess.run(["afplay", file_path], check=False)
            elif system == 'Linux':
                result = subprocess.run(["aplay", file_path],
                                        capture_output=True, check=False)
                if result.returncode != 0:
                    subprocess.run(["mpg123", file_path],
                                    capture_output=True, check=False)
            elif system == 'Windows':
                print("Windows系统建议使用pyttsx3引擎")
        except FileNotFoundError:
            print("⚠️ 未找到系统播放命令")
        except Exception as e:
            print(f"播放失败: {e}")
    
    def save_to_file(self, text: str, file_path: str):
        """
        将文本转为语音并保存到文件
        
        Args:
            text: 文本内容
            file_path: 保存路径
        """
        if GTTS_AVAILABLE:
            try:
                tts = gTTS(text=text, lang=self.language[:2], slow=self.slow)
                tts.save(file_path)
                print(f"💾 语音已保存到: {file_path}")
            except Exception as e:
                print(f"保存失败: {e}")
        else:
            print("⚠️ 需要安装gTTS来保存语音文件")
    
    def set_language(self, language: str):
        """
        设置语言
        
        Args:
            language: 语言代码
        """
        self.language = language
    
    def set_speed(self, slow: bool):
        """
        设置语速
        
        Args:
            slow: 是否慢速
        """
        self.slow = slow
        
        if self._pyttsx3_engine:
            rate = 120 if slow else 150
            self._pyttsx3_engine.setProperty('rate', rate)
    
    def get_available_engines(self) -> list:
        """获取可用的TTS引擎列表"""
        engines = []
        if GTTS_AVAILABLE:
            engines.append('gtts')
        if PYTTSX3_AVAILABLE:
            engines.append('pyttsx3')
        return engines
    
    def switch_engine(self, engine: str):
        """
        切换TTS引擎
        
        Args:
            engine: 引擎类型
        """
        if engine == 'pyttsx3' and not self._pyttsx3_engine:
            self._init_pyttsx3()
        self.engine_type = engine
    
    def __del__(self):
        """清理资源"""
        # 清理临时目录
        try:
            import shutil
            shutil.rmtree(self.temp_dir, ignore_errors=True)
        except Exception:
            pass
        
        # 关闭pygame
        if PYGAME_AVAILABLE:
            try:
                pygame.mixer.quit()
            except Exception:
                pass
