# scripts/sample_style.py
import random

def sample_style(style_cfg):
    length_min, length_max = style_cfg["length_range"]
    return {
        "text_type": random.choice(style_cfg["text_types"]),
        "tone": random.choice(style_cfg["tones"]),
        "length": random.randint(int(length_min), int(length_max)),
    }
