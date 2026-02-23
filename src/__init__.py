"""
PetVoice AI - 宠物语音翻译系统
"""

__version__ = '2.0.0'

# 核心模块（始终可用）
from .audio_processor import AudioProcessor
from .feature_extractor import FeatureExtractor
from .pet_classifier import PetClassifier
from .translator import PetTranslator, TranslationResult
from .tts_engine import TTSEngine
from .audio_generator import generate_synthetic_audio

# 混合模式模块（依赖 openai，按需导入）
try:
    from .yamnet_analyzer import YAMNetAnalyzer
    from .llm_translator import LLMTranslator
except ImportError:
    YAMNetAnalyzer = None
    LLMTranslator = None

__all__ = [
    'AudioProcessor',
    'FeatureExtractor',
    'PetClassifier',
    'PetTranslator',
    'TranslationResult',
    'TTSEngine',
    'YAMNetAnalyzer',
    'LLMTranslator',
    'generate_synthetic_audio',
]
