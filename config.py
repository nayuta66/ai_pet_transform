"""
PetVoice AI 配置文件
"""

# 音频配置
AUDIO_CONFIG = {
    'sample_rate': 16000,        # 采样率
    'channels': 1,                # 单声道
    'chunk_size': 1024,           # 缓冲区大小
    'record_seconds': 3,          # 默认录音时长
    'format': 'int16',            # 音频格式
}

# 特征提取配置
FEATURE_CONFIG = {
    'n_mfcc': 40,                 # MFCC系数数量
    'n_mels': 128,                # Mel滤波器数量
    'n_fft': 2048,                # FFT窗口大小
    'hop_length': 512,            # 帧移
    'fmin': 20,                   # 最低频率
    'fmax': 8000,                 # 最高频率
}

# 模型配置
MODEL_CONFIG = {
    'input_shape': (128, 128, 1), # 输入形状
    'batch_size': 32,
    'epochs': 100,
    'learning_rate': 0.001,
}

# 猫咪情绪类别
CAT_EMOTIONS = {
    'meow': {
        'name': '喵喵叫',
        'description': '正常交流',
        'messages': [
            '主人，你好呀！',
            '我在这里呢！',
            '注意我一下嘛~',
            '嗨，我想跟你说话！',
        ]
    },
    'purr': {
        'name': '咕噜声',
        'description': '满足放松',
        'messages': [
            '好舒服啊，继续摸我~',
            '我现在超级开心！',
            '这感觉太棒了！',
            '我爱你，主人！',
        ]
    },
    'hungry': {
        'name': '饥饿叫',
        'description': '想要食物',
        'messages': [
            '主人，我饿了！',
            '该吃饭了吧？',
            '我的碗空了呢！',
            '快给我好吃的！',
        ]
    },
    'hiss': {
        'name': '嘶叫',
        'description': '警告恐惧',
        'messages': [
            '离我远点！',
            '我很害怕，别过来！',
            '警告你，我要发火了！',
            '让我静一静！',
        ]
    },
    'yowl': {
        'name': '嚎叫',
        'description': '痛苦或发情',
        'messages': [
            '我不舒服...',
            '我需要帮助！',
            '有点难受...',
            '主人，关心我一下！',
        ]
    },
    'trill': {
        'name': '颤音',
        'description': '兴奋问候',
        'messages': [
            '太棒了！',
            '我好开心见到你！',
            '终于等到你回来了！',
            '我好兴奋！',
        ]
    },
    'chirp': {
        'name': '唧唧声',
        'description': '狩猎本能',
        'messages': [
            '我看到猎物了！',
            '那是什么？让我去抓！',
            '好想出去玩！',
            '那只鸟看起来很美味！',
        ]
    },
}

# 狗狗情绪类别
DOG_EMOTIONS = {
    'bark_alert': {
        'name': '警戒吠叫',
        'description': '发现异常',
        'messages': [
            '有人来了！',
            '主人注意！有情况！',
            '我听到声音了！',
            '门外有动静！',
        ]
    },
    'bark_excited': {
        'name': '兴奋吠叫',
        'description': '开心激动',
        'messages': [
            '太开心了！要出去玩吗？',
            '耶！我最喜欢这个了！',
            '我好兴奋！',
            '终于等到了！',
        ]
    },
    'whine': {
        'name': '呜咽',
        'description': '焦虑需要',
        'messages': [
            '主人别走...',
            '我有点害怕...',
            '能陪陪我吗？',
            '我想你了...',
        ]
    },
    'growl': {
        'name': '低吼',
        'description': '警告保护',
        'messages': [
            '这是我的！别碰！',
            '退后，我在警告你！',
            '我会保护主人的！',
            '不要再靠近了！',
        ]
    },
    'howl': {
        'name': '嚎叫',
        'description': '孤独交流',
        'messages': [
            '好孤单啊...',
            '有没有朋友在？',
            '主人你在哪里？',
            '我在呼唤同伴！',
        ]
    },
    'playful': {
        'name': '玩耍叫',
        'description': '邀请玩耍',
        'messages': [
            '来玩啊来玩啊！',
            '扔球球给我！',
            '追我呀！',
            '我们一起玩吧！',
        ]
    },
    'hungry': {
        'name': '饥饿叫',
        'description': '想要食物',
        'messages': [
            '主人，饭饭呢？',
            '我的肚子在咕咕叫！',
            '该吃饭了吧？',
            '我闻到好香的味道！',
        ]
    },
    'pain': {
        'name': '痛苦叫',
        'description': '不适疼痛',
        'messages': [
            '好痛...',
            '我不舒服，帮帮我...',
            '主人，我受伤了...',
            '需要去看医生吗？',
        ]
    },
}

# TTS配置
TTS_CONFIG = {
    'language': 'zh-CN',
    'slow': False,
    'engine': 'gtts',  # 'gtts' 或 'pyttsx3'
}

# 检测阈值
DETECTION_CONFIG = {
    'min_confidence': 0.6,        # 最低置信度
    'silence_threshold': 0.02,    # 静音阈值
    'min_duration': 0.3,          # 最短持续时间(秒)
    'max_duration': 5.0,          # 最长持续时间(秒)
}

# 大模型 API 配置
# 支持 OpenAI 兼容接口：OpenAI / DeepSeek / 通义千问 / Moonshot / GLM 等
LLM_CONFIG = {
    'api_key': '',                                  # 你的 API Key（也可通过环境变量 PET_LLM_API_KEY 设置）
    'base_url': 'https://api.deepseek.com/v1',     # API 地址（按需切换）
    'model': 'deepseek-chat',                       # 模型名称
    # 常用配置示例：
    # OpenAI:     base_url='https://api.openai.com/v1',          model='gpt-4o-mini'
    # DeepSeek:   base_url='https://api.deepseek.com/v1',        model='deepseek-chat'
    # Moonshot:   base_url='https://api.moonshot.cn/v1',         model='moonshot-v1-8k'
    # 通义千问:    base_url='https://dashscope.aliyuncs.com/compatible-mode/v1', model='qwen-turbo'
}
