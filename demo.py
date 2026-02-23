#!/usr/bin/env python3
"""
PetVoice AI - 演示脚本
展示系统功能，无需麦克风即可运行
"""

import sys
import numpy as np
import time

# 添加src到路径
sys.path.insert(0, '.')

from src.audio_processor import AudioProcessor
from src.feature_extractor import FeatureExtractor
from src.pet_classifier import PetClassifier
from src.translator import PetTranslator
from src.tts_engine import TTSEngine
from src.audio_generator import generate_synthetic_audio
from config import CAT_EMOTIONS, DOG_EMOTIONS


def demo_pipeline():
    """演示完整的处理流程"""
    print("=" * 60)
    print("🐾 PetVoice AI - 演示模式")
    print("=" * 60)
    print("\n本演示将展示系统的完整处理流程，无需麦克风输入。\n")
    
    # 初始化组件
    print("📦 初始化组件...")
    audio_processor = AudioProcessor()
    feature_extractor = FeatureExtractor()
    cat_classifier = PetClassifier(pet_type='cat')
    dog_classifier = PetClassifier(pet_type='dog')
    cat_translator = PetTranslator(pet_type='cat')
    dog_translator = PetTranslator(pet_type='dog')
    
    # 检查TTS可用性
    tts = TTSEngine()
    available_engines = tts.get_available_engines()
    print(f"✅ 可用TTS引擎: {available_engines if available_engines else '无 (仅文本输出)'}")
    
    print("\n" + "-" * 60)
    
    # 演示猫咪叫声识别
    print("\n🐱 === 猫咪叫声识别演示 ===\n")
    
    cat_emotions_to_demo = ['meow', 'purr', 'hungry', 'hiss']
    
    for emotion in cat_emotions_to_demo:
        print(f"📍 模拟: {CAT_EMOTIONS[emotion]['name']} ({emotion})")
        
        # 生成模拟音频
        audio = generate_synthetic_audio(emotion, pet_type='cat')
        print(f"   音频长度: {len(audio)/16000:.2f}秒")
        
        # 预处理
        processed = audio_processor.preprocess_audio(audio)
        
        # 特征提取
        features = feature_extractor.prepare_for_model(processed)
        print(f"   特征形状: {features.shape}")
        
        # 分类
        prediction = cat_classifier.predict(features)
        print(f"   预测类别: {prediction['class']} ({prediction['confidence']:.1%})")
        
        # 翻译
        result = cat_translator.translate(prediction)
        print(f"   🔊 翻译: {result.message}")
        
        # 播放（如果TTS可用）
        if available_engines and emotion == 'meow':  # 只播放一个示例
            print("   正在播放语音...")
            tts.speak(result.message, blocking=True)
        
        print()
        time.sleep(0.5)
    
    print("-" * 60)
    
    # 演示狗狗叫声识别
    print("\n🐕 === 狗狗叫声识别演示 ===\n")
    
    dog_emotions_to_demo = ['bark_alert', 'whine', 'howl', 'playful']
    
    for emotion in dog_emotions_to_demo:
        print(f"📍 模拟: {DOG_EMOTIONS[emotion]['name']} ({emotion})")
        
        # 生成模拟音频
        audio = generate_synthetic_audio(emotion, pet_type='dog')
        print(f"   音频长度: {len(audio)/16000:.2f}秒")
        
        # 预处理
        processed = audio_processor.preprocess_audio(audio)
        
        # 特征提取
        features = feature_extractor.prepare_for_model(processed)
        
        # 分类
        prediction = dog_classifier.predict(features)
        print(f"   预测类别: {prediction['class']} ({prediction['confidence']:.1%})")
        
        # 翻译
        result = dog_translator.translate(prediction)
        print(f"   🔊 翻译: {result.message}")
        
        print()
        time.sleep(0.5)
    
    print("-" * 60)
    
    # 显示所有支持的情绪类别
    print("\n📋 === 支持的情绪类别 ===\n")
    
    print("🐱 猫咪情绪:")
    for key, value in CAT_EMOTIONS.items():
        print(f"   • {value['name']} ({key}): {value['description']}")
    
    print("\n🐕 狗狗情绪:")
    for key, value in DOG_EMOTIONS.items():
        print(f"   • {value['name']} ({key}): {value['description']}")
    
    print("\n" + "=" * 60)
    print("✅ 演示完成！")
    print("=" * 60)
    
    # 使用提示
    print("""
📖 使用说明:

1. 实时翻译模式 (需要麦克风):
   python main.py                # 猫咪模式
   python main.py -p dog         # 狗狗模式

2. 从音频文件翻译:
   python main.py -f your_audio.wav

3. 录制并翻译:
   python main.py -r 5           # 录制5秒

4. 更多选项:
   python main.py --help
""")


def demo_feature_extraction():
    """演示特征提取"""
    print("\n🔬 === 特征提取演示 ===\n")
    
    feature_extractor = FeatureExtractor()
    
    # 生成测试音频
    audio = generate_synthetic_audio('meow', 'cat')
    
    print("提取的特征:")
    
    # MFCC
    mfcc = feature_extractor.extract_mfcc(audio)
    print(f"  • MFCC: {mfcc.shape}")
    
    # Mel频谱图
    mel_spec = feature_extractor.extract_mel_spectrogram(audio)
    print(f"  • Mel频谱图: {mel_spec.shape}")
    
    # 频谱质心
    centroid = feature_extractor.extract_spectral_centroid(audio)
    print(f"  • 频谱质心: 均值 {np.mean(centroid):.1f} Hz")
    
    # 过零率
    zcr = feature_extractor.extract_zero_crossing_rate(audio)
    print(f"  • 过零率: 均值 {np.mean(zcr):.4f}")
    
    # RMS能量
    rms = feature_extractor.extract_rms(audio)
    print(f"  • RMS能量: 均值 {np.mean(rms):.4f}")
    
    # 统计特征
    stats = feature_extractor.extract_statistics(audio)
    print(f"  • 统计特征:")
    for key, value in stats.items():
        print(f"      {key}: {value:.4f}")


def demo_interactive():
    """交互式演示"""
    print("\n🎮 === 交互式演示 ===\n")
    
    cat_classifier = PetClassifier(pet_type='cat')
    dog_classifier = PetClassifier(pet_type='dog')
    cat_translator = PetTranslator(pet_type='cat')
    dog_translator = PetTranslator(pet_type='dog')
    audio_processor = AudioProcessor()
    feature_extractor = FeatureExtractor()
    tts = TTSEngine()
    
    while True:
        print("\n选择操作:")
        print("  1. 模拟猫咪叫声")
        print("  2. 模拟狗狗叫声")
        print("  3. 查看情绪类别")
        print("  4. 退出")
        
        choice = input("\n请输入选项 (1-4): ").strip()
        
        if choice == '1':
            print("\n猫咪情绪选项:")
            emotions = list(CAT_EMOTIONS.keys())
            for i, e in enumerate(emotions, 1):
                print(f"  {i}. {CAT_EMOTIONS[e]['name']} ({e})")
            
            try:
                idx = int(input("选择情绪 (1-{}): ".format(len(emotions)))) - 1
                if 0 <= idx < len(emotions):
                    emotion = emotions[idx]
                    audio = generate_synthetic_audio(emotion, 'cat')
                    processed = audio_processor.preprocess_audio(audio)
                    features = feature_extractor.prepare_for_model(processed)
                    prediction = cat_classifier.predict(features)
                    result = cat_translator.translate(prediction)
                    print(f"\n🐱 {result}")
                    tts.speak(result.message)
            except (ValueError, IndexError):
                print("无效输入")
                
        elif choice == '2':
            print("\n狗狗情绪选项:")
            emotions = list(DOG_EMOTIONS.keys())
            for i, e in enumerate(emotions, 1):
                print(f"  {i}. {DOG_EMOTIONS[e]['name']} ({e})")
            
            try:
                idx = int(input("选择情绪 (1-{}): ".format(len(emotions)))) - 1
                if 0 <= idx < len(emotions):
                    emotion = emotions[idx]
                    audio = generate_synthetic_audio(emotion, 'dog')
                    processed = audio_processor.preprocess_audio(audio)
                    features = feature_extractor.prepare_for_model(processed)
                    prediction = dog_classifier.predict(features)
                    result = dog_translator.translate(prediction)
                    print(f"\n🐕 {result}")
                    tts.speak(result.message)
            except (ValueError, IndexError):
                print("无效输入")
                
        elif choice == '3':
            print("\n🐱 猫咪情绪:")
            for key, value in CAT_EMOTIONS.items():
                print(f"   • {value['name']}: {value['description']}")
            print("\n🐕 狗狗情绪:")
            for key, value in DOG_EMOTIONS.items():
                print(f"   • {value['name']}: {value['description']}")
                
        elif choice == '4':
            print("\n再见! 🐾")
            break
        else:
            print("无效选项，请重试")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='PetVoice AI 演示')
    parser.add_argument('--mode', choices=['full', 'features', 'interactive'],
                       default='full', help='演示模式')
    
    args = parser.parse_args()
    
    if args.mode == 'full':
        demo_pipeline()
    elif args.mode == 'features':
        demo_feature_extraction()
    elif args.mode == 'interactive':
        demo_interactive()
