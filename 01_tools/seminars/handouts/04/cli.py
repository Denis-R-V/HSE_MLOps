"""Утилиты разработчика на Fire."""

from pathlib import Path

import fire

CONFIGS = str(Path(__file__).resolve().parents[2] / "configs")


class Data:
    """Генерация и осмотр данных."""

    def generate(self, out="data/raw/customers.csv", n_rows=20_000, seed=20240901):
        """Сгенерировать сырой датасет в CSV."""
        from churn.data import generate

        Path(out).parent.mkdir(parents=True, exist_ok=True)
        generate(n_rows=n_rows, seed=seed).to_csv(out, index=False)
        return out

    def peek(self, path="data/raw/customers.csv", n=5):
        """Первые строки, размер и пропуски."""
        df = _read(path)
        na = df.isna().sum()
        return "\n".join(
            [
                f"{path}: {df.shape[0]} строк x {df.shape[1]} колонок",
                df.head(n).to_string(),
                f"пропуски: {na[na > 0].to_dict() or 'нет'}",
            ]
        )


class Config:
    """Инспекция конфигурации без запуска пайплайна."""

    def show(self, *overrides, resolve=True):
        """Собрать конфиг Hydra программно и напечатать."""
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from omegaconf import OmegaConf

        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base="1.3", config_dir=CONFIGS):
            cfg = compose(config_name="config", overrides=list(overrides))
        return OmegaConf.to_yaml(cfg, resolve=resolve)


class Cli:
    """Утилиты churn-mlops. Пайплайн запускается через `dvc repro`."""

    data = Data()
    config = Config()


def _read(path):
    import pandas as pd

    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


def main():
    fire.Fire(Cli, name="churn")


if __name__ == "__main__":
    main()
