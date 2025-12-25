import random

def sample_style_from_pool(style_pool: dict) -> dict:
    """
    从真实数据诱导得到的 style_pool 中，
    为每个维度各采样一个风格
    """
    sampled = {}
    for dim, candidates in style_pool.items():
        sampled_item = random.choice(candidates)
        sampled[dim] = {
            "name": sampled_item["name"],
            "description": sampled_item["description"]
        }
    return sampled
