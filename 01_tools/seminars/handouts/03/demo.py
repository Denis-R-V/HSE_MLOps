import fire

def train(n_estimators: int = 100, max_depth: int = 10) -> str:
    """Обучить модель."""
    return f"обучено: {n_estimators} деревьев, глубина {max_depth}"

fire.Fire(train)
