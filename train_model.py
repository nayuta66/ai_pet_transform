#!/usr/bin/env python3
"""
模型训练脚本
用于训练宠物叫声分类模型
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path

# 添加src到路径
sys.path.insert(0, '.')

from src.feature_extractor import FeatureExtractor
from src.pet_classifier import PetClassifier
from src.audio_generator import generate_synthetic_audio
from config import CAT_EMOTIONS, DOG_EMOTIONS, MODEL_CONFIG


def create_synthetic_dataset(pet_type: str, samples_per_class: int = 100,
                            sample_rate: int = 16000, duration: float = 2.0):
    """
    创建合成数据集（用于演示和测试）
    
    Args:
        pet_type: 宠物类型
        samples_per_class: 每个类别的样本数
        sample_rate: 采样率
        duration: 音频时长
        
    Returns:
        Tuple: (特征数据, 标签)
    """
    print(f"📊 生成合成数据集 ({pet_type})...")
    
    emotions = CAT_EMOTIONS if pet_type == 'cat' else DOG_EMOTIONS
    class_names = list(emotions.keys())
    num_classes = len(class_names)
    
    feature_extractor = FeatureExtractor(sample_rate=sample_rate)
    
    X = []
    y = []
    
    for class_idx, emotion in enumerate(class_names):
        print(f"  生成 {emotion} 样本... ({class_idx + 1}/{num_classes})")
        
        for i in range(samples_per_class):
            # 生成合成音频
            audio = generate_synthetic_audio(emotion, pet_type, duration, sample_rate)
            
            # 提取特征
            features = feature_extractor.prepare_for_model(audio)
            
            X.append(features)
            y.append(class_idx)
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"✅ 数据集生成完成: {X.shape[0]} 样本, {num_classes} 类别")
    
    return X, y


def load_real_dataset(data_dir: str, pet_type: str):
    """
    加载真实数据集
    
    数据目录结构:
    data_dir/
        cat/
            meow/
                audio1.wav
                audio2.wav
            purr/
                ...
        dog/
            bark_alert/
                ...
    
    Args:
        data_dir: 数据目录
        pet_type: 宠物类型
        
    Returns:
        Tuple: (特征数据, 标签)
    """
    print(f"📂 加载真实数据集: {data_dir}")
    
    emotions = CAT_EMOTIONS if pet_type == 'cat' else DOG_EMOTIONS
    class_names = list(emotions.keys())
    
    from src.audio_processor import AudioProcessor
    
    audio_processor = AudioProcessor()
    feature_extractor = FeatureExtractor()
    
    X = []
    y = []
    
    base_path = Path(data_dir) / pet_type
    
    for class_idx, emotion in enumerate(class_names):
        emotion_path = base_path / emotion
        
        if not emotion_path.exists():
            print(f"  ⚠️ 目录不存在: {emotion_path}")
            continue
        
        audio_files = list(emotion_path.glob('*.wav')) + list(emotion_path.glob('*.mp3'))
        print(f"  加载 {emotion}: {len(audio_files)} 文件")
        
        for audio_file in audio_files:
            try:
                audio, sr = audio_processor.load_audio_file(str(audio_file))
                features = feature_extractor.prepare_for_model(audio)
                X.append(features)
                y.append(class_idx)
            except Exception as e:
                print(f"    ❌ 加载失败 {audio_file}: {e}")
    
    if not X:
        raise ValueError("未找到有效的音频文件")
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"✅ 数据集加载完成: {X.shape[0]} 样本")
    
    return X, y


def train_model(pet_type: str, X: np.ndarray, y: np.ndarray,
               validation_split: float = 0.2, save_path: str = None):
    """
    训练模型
    
    Args:
        pet_type: 宠物类型
        X: 特征数据
        y: 标签
        validation_split: 验证集比例
        save_path: 模型保存路径
        
    Returns:
        Tuple: (模型, 训练历史)
    """
    print(f"\n🏋️ 开始训练模型 ({pet_type})...")
    
    # 打乱数据
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]
    
    # 分割数据集
    split_idx = int(len(X) * (1 - validation_split))
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    print(f"  训练集: {len(X_train)} 样本")
    print(f"  验证集: {len(X_val)} 样本")
    
    # 创建分类器
    classifier = PetClassifier(pet_type=pet_type)
    
    # 训练
    try:
        history = classifier.train(
            X_train, y_train,
            X_val, y_val,
            epochs=MODEL_CONFIG['epochs'],
            batch_size=MODEL_CONFIG['batch_size']
        )
        
        # 保存模型
        if save_path:
            classifier.save_model(save_path)
        
        return classifier, history
        
    except Exception as e:
        print(f"❌ 训练失败: {e}")
        print("请确保已安装TensorFlow: pip install tensorflow")
        return None, None


def evaluate_model(classifier: PetClassifier, X_test: np.ndarray, y_test: np.ndarray):
    """
    评估模型
    
    Args:
        classifier: 分类器
        X_test: 测试特征
        y_test: 测试标签
    """
    print("\n📊 评估模型...")
    
    correct = 0
    predictions = []
    
    for i in range(len(X_test)):
        result = classifier.predict(X_test[i])
        pred_class = classifier.class_names.index(result['class'])
        predictions.append(pred_class)
        if pred_class == y_test[i]:
            correct += 1
    
    accuracy = correct / len(X_test)
    print(f"  准确率: {accuracy:.2%}")
    
    # 混淆矩阵
    print("\n  混淆矩阵:")
    num_classes = len(classifier.class_names)
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    
    for true, pred in zip(y_test, predictions):
        confusion[true][pred] += 1
    
    # 打印
    print("    " + " ".join([f"{c[:4]:>5}" for c in classifier.class_names]))
    for i, row in enumerate(confusion):
        print(f"  {classifier.class_names[i][:4]:>4} " + " ".join([f"{v:>5}" for v in row]))
    
    return accuracy


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='训练宠物叫声分类模型',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用合成数据训练（演示用）
  python train_model.py -p cat --synthetic
  
  # 使用真实数据训练
  python train_model.py -p cat -d ./data
  
  # 指定输出路径
  python train_model.py -p dog -o ./models/dog_classifier.h5
        """
    )
    
    parser.add_argument(
        '-p', '--pet',
        choices=['cat', 'dog'],
        default='cat',
        help='宠物类型'
    )
    
    parser.add_argument(
        '-d', '--data',
        type=str,
        help='真实数据目录'
    )
    
    parser.add_argument(
        '--synthetic',
        action='store_true',
        help='使用合成数据集'
    )
    
    parser.add_argument(
        '-n', '--num-samples',
        type=int,
        default=100,
        help='每类样本数（合成数据）'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        help='模型保存路径'
    )
    
    parser.add_argument(
        '-e', '--epochs',
        type=int,
        default=MODEL_CONFIG['epochs'],
        help='训练轮数'
    )
    
    args = parser.parse_args()
    
    # 更新配置
    MODEL_CONFIG['epochs'] = args.epochs
    
    # 生成或加载数据
    if args.synthetic or not args.data:
        X, y = create_synthetic_dataset(args.pet, args.num_samples)
    else:
        X, y = load_real_dataset(args.data, args.pet)
    
    # 确定保存路径
    if args.output:
        save_path = args.output
    else:
        os.makedirs('models', exist_ok=True)
        save_path = f'models/{args.pet}_classifier.h5'
    
    # 训练
    classifier, history = train_model(args.pet, X, y, save_path=save_path)
    
    if classifier is not None:
        # 简单评估
        evaluate_model(classifier, X, y)
        
        print(f"\n✅ 训练完成！模型已保存到: {save_path}")


if __name__ == "__main__":
    main()
