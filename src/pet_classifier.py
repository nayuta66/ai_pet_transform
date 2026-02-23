"""
宠物叫声分类模型
使用深度学习对猫狗叫声进行情绪/意图分类
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import json
import os

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("Warning: TensorFlow not available. Using rule-based classifier.")

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_CONFIG, CAT_EMOTIONS, DOG_EMOTIONS


class PetClassifier:
    """宠物叫声分类器"""
    
    def __init__(self, pet_type: str = 'cat', model_path: Optional[str] = None):
        """
        初始化分类器
        
        Args:
            pet_type: 宠物类型，'cat' 或 'dog'
            model_path: 预训练模型路径
        """
        self.pet_type = pet_type
        self.model_path = model_path
        self.model = None
        
        # 获取类别
        if pet_type == 'cat':
            self.emotions = CAT_EMOTIONS
        else:
            self.emotions = DOG_EMOTIONS
        
        self.class_names = list(self.emotions.keys())
        self.num_classes = len(self.class_names)
        
        # 加载或创建模型
        if model_path and os.path.exists(model_path) and TF_AVAILABLE:
            self.load_model(model_path)
        elif TF_AVAILABLE:
            self.model = self._build_model()
    
    def _build_model(self) -> 'keras.Model':
        """
        构建CNN分类模型
        
        Returns:
            keras.Model: 编译好的模型
        """
        input_shape = MODEL_CONFIG['input_shape']
        
        model = models.Sequential([
            # 第一个卷积块
            layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # 第二个卷积块
            layers.Conv2D(64, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # 第三个卷积块
            layers.Conv2D(128, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # 第四个卷积块
            layers.Conv2D(256, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.GlobalAveragePooling2D(),
            
            # 全连接层
            layers.Dense(256),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.Dropout(0.5),
            
            layers.Dense(128),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.Dropout(0.3),
            
            # 输出层
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=MODEL_CONFIG['learning_rate']),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def predict(self, features: np.ndarray) -> Dict:
        """
        预测音频类别
        
        Args:
            features: 特征数据 (来自 FeatureExtractor.prepare_for_model)
            
        Returns:
            Dict: 预测结果，包含类别和置信度
        """
        if self.model is not None and TF_AVAILABLE:
            return self._model_predict(features)
        else:
            return self._rule_based_predict(features)
    
    def _model_predict(self, features: np.ndarray) -> Dict:
        """使用深度学习模型预测"""
        # 确保输入形状正确
        if len(features.shape) == 3:
            features = np.expand_dims(features, axis=0)
        
        # 预测
        predictions = self.model.predict(features, verbose=0)
        
        # 获取最高概率的类别
        class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][class_idx])
        class_name = self.class_names[class_idx]
        
        # 获取所有类别的概率
        all_probs = {
            name: float(predictions[0][i]) 
            for i, name in enumerate(self.class_names)
        }
        
        return {
            'class': class_name,
            'confidence': confidence,
            'emotion_info': self.emotions[class_name],
            'all_probabilities': all_probs
        }
    
    def _rule_based_predict(self, features: np.ndarray) -> Dict:
        """
        基于规则的预测（当深度学习模型不可用时）
        使用音频特征的统计分析来判断情绪
        
        Args:
            features: Mel频谱图特征
            
        Returns:
            Dict: 预测结果
        """
        # 提取一些基本统计特征
        mean_energy = np.mean(features)
        std_energy = np.std(features)
        max_energy = np.max(features)
        
        # 频谱特征
        spectral_mean = np.mean(features, axis=1)  # 各频带的平均能量
        low_freq_energy = np.mean(spectral_mean[:32])  # 低频能量
        high_freq_energy = np.mean(spectral_mean[96:])  # 高频能量
        
        # 时间特征
        temporal_mean = np.mean(features, axis=0)  # 各时间帧的平均能量
        onset_energy = np.mean(temporal_mean[:10])  # 起始能量
        
        # 基于规则判断情绪
        if self.pet_type == 'cat':
            return self._cat_rule_predict(
                mean_energy, std_energy, max_energy,
                low_freq_energy, high_freq_energy, onset_energy
            )
        else:
            return self._dog_rule_predict(
                mean_energy, std_energy, max_energy,
                low_freq_energy, high_freq_energy, onset_energy
            )
    
    def _cat_rule_predict(self, mean_energy, std_energy, max_energy,
                          low_freq_energy, high_freq_energy, onset_energy) -> Dict:
        """猫咪叫声规则判断"""
        scores = {}
        
        # 喵喵叫：中等能量，稳定
        scores['meow'] = 0.5 + 0.3 * (1 - abs(mean_energy - 0.5)) - 0.2 * std_energy
        
        # 咕噜声：低频为主，能量低
        scores['purr'] = 0.3 + 0.5 * low_freq_energy - 0.3 * high_freq_energy
        
        # 饥饿叫：重复性，中高能量
        scores['hungry'] = 0.4 + 0.4 * mean_energy + 0.2 * std_energy
        
        # 嘶叫：高频突出，能量高
        scores['hiss'] = 0.2 + 0.6 * high_freq_energy + 0.2 * max_energy
        
        # 嚎叫：能量高，持续时间长
        scores['yowl'] = 0.3 + 0.5 * max_energy + 0.2 * mean_energy
        
        # 颤音：快速变化
        scores['trill'] = 0.4 + 0.4 * std_energy + 0.2 * onset_energy
        
        # 唧唧声：高频，短促
        scores['chirp'] = 0.3 + 0.5 * high_freq_energy + 0.2 * onset_energy
        
        # 归一化
        total = sum(scores.values())
        for key in scores:
            scores[key] /= total
        
        # 找到最高分的类别
        best_class = max(scores, key=scores.get)
        confidence = scores[best_class]
        
        return {
            'class': best_class,
            'confidence': confidence,
            'emotion_info': self.emotions[best_class],
            'all_probabilities': scores
        }
    
    def _dog_rule_predict(self, mean_energy, std_energy, max_energy,
                          low_freq_energy, high_freq_energy, onset_energy) -> Dict:
        """狗狗叫声规则判断"""
        scores = {}
        
        # 警戒吠叫：突然，能量高
        scores['bark_alert'] = 0.3 + 0.5 * onset_energy + 0.2 * max_energy
        
        # 兴奋吠叫：快速重复
        scores['bark_excited'] = 0.4 + 0.4 * std_energy + 0.2 * mean_energy
        
        # 呜咽：低频，能量低
        scores['whine'] = 0.3 + 0.5 * low_freq_energy - 0.2 * high_freq_energy
        
        # 低吼：非常低频
        scores['growl'] = 0.2 + 0.6 * low_freq_energy + 0.2 * mean_energy
        
        # 嚎叫：持续，有音调变化
        scores['howl'] = 0.3 + 0.4 * mean_energy + 0.3 * (1 - std_energy)
        
        # 玩耍叫：中等能量，欢快
        scores['playful'] = 0.4 + 0.3 * mean_energy + 0.3 * std_energy
        
        # 饥饿：持续，中等能量
        scores['hungry'] = 0.4 + 0.4 * mean_energy - 0.2 * max_energy
        
        # 痛苦叫：高能量，突然
        scores['pain'] = 0.2 + 0.5 * max_energy + 0.3 * onset_energy
        
        # 归一化
        total = sum(scores.values())
        for key in scores:
            scores[key] /= total
        
        # 找到最高分的类别
        best_class = max(scores, key=scores.get)
        confidence = scores[best_class]
        
        return {
            'class': best_class,
            'confidence': confidence,
            'emotion_info': self.emotions[best_class],
            'all_probabilities': scores
        }
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None,
              epochs: int = None, batch_size: int = None) -> Dict:
        """
        训练模型
        
        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            y_val: 验证标签
            epochs: 训练轮数
            batch_size: 批大小
            
        Returns:
            Dict: 训练历史
        """
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow not available. Cannot train model.")
        
        epochs = epochs or MODEL_CONFIG['epochs']
        batch_size = batch_size or MODEL_CONFIG['batch_size']
        
        # 转换标签为one-hot
        if len(y_train.shape) == 1:
            y_train = keras.utils.to_categorical(y_train, self.num_classes)
        if y_val is not None and len(y_val.shape) == 1:
            y_val = keras.utils.to_categorical(y_val, self.num_classes)
        
        # 回调函数
        callbacks = [
            keras.callbacks.EarlyStopping(
                patience=10,
                restore_best_weights=True,
                monitor='val_loss' if X_val is not None else 'loss'
            ),
            keras.callbacks.ReduceLROnPlateau(
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                monitor='val_loss' if X_val is not None else 'loss'
            )
        ]
        
        # 训练
        validation_data = (X_val, y_val) if X_val is not None else None
        
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1
        )
        
        return history.history
    
    def save_model(self, path: str):
        """保存模型"""
        if self.model is not None and TF_AVAILABLE:
            self.model.save(path)
            print(f"✅ 模型已保存到: {path}")
            
            # 保存类别信息
            meta_path = path.replace('.h5', '_meta.json')
            with open(meta_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'pet_type': self.pet_type,
                    'class_names': self.class_names,
                    'num_classes': self.num_classes
                }, f, ensure_ascii=False, indent=2)
    
    def load_model(self, path: str):
        """加载模型"""
        if TF_AVAILABLE:
            self.model = keras.models.load_model(path)
            print(f"✅ 模型已加载: {path}")
            
            # 加载类别信息
            meta_path = path.replace('.h5', '_meta.json')
            if os.path.exists(meta_path):
                with open(meta_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                    self.class_names = meta['class_names']
                    self.num_classes = meta['num_classes']
    
    def summary(self):
        """打印模型摘要"""
        if self.model is not None:
            self.model.summary()
        else:
            print("模型未初始化")
            print(f"类别数量: {self.num_classes}")
            print(f"类别名称: {self.class_names}")
