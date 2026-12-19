# Учебные материалы по MLOps / LLMOps

Магистратура «Искусственный интеллект», НИУ ВШЭ.

Практический курс: от структуры ML-проекта до продового сервинга ML- и LLM-моделей.

Предполагаемые базовые знания: Docker, Docker Compose, Python, основы Classic ML, CV, TextGen.

## Темы

| № | Тема | Преподаватель | Л / С |
|---|------|---------------|-------|
| [01](01_tools/) | uv, poetry, dvc, pre-commit, hydra, fire, структура ML-проекта | Марк Блуменау | 1 / 1 |
| [02](02_airflow/) | Airflow | Марк Блуменау | 1 / 2 |
| [03](03_compose_mlops/) | Compose-сборка проекта | Евгений Чернов | 1 / 2 |
| [04](04_triton_tensorrt_openvino/) | Triton, TensorRT, OpenVINO | Иван Копылов | 1 / 2 |
| [05](05_vllm_sglang/) | vLLM, SGLang | Иван Копылов | 2 / 2 |
| [06](06_llm_gateway/) | LLM-гейтвей + observability, RBAC, API | Евгений Чернов | 1 / 2 |

## Видеозаписи занятий

Плейлисты курса: [YouTube](https://www.youtube.com/playlist?list=PLSOUtPcUXGlw) | [LEAP](https://leap-platform.ru/share/p/f6ffd78d-d523-4666-9afa-35332949595d).

| Дата | Тема | YouTube | LEAP |
|---|---|---|---|
| 08.09.2026 | Инструменты воспроизводимости ML-проектов | [Видео](https://www.youtube.com/watch?v=jO98VziK5qg) | — |
| 10.09.2026 | Версионирование данных и пайплайнов | [Видео](https://www.youtube.com/watch?v=5hrCik7dHXc) | — |
| 15.09.2026 | Инструменты MLOps: UV, Hydra, DVC, pre-commit | [Видео](https://www.youtube.com/watch?v=VCaYkUSZuL0) | — |
| 21.09.2026 | Apache Airflow для оркестрации пайплайнов | [Видео](https://www.youtube.com/watch?v=ieunlDCWiQ8) | [Видео](https://leap-platform.ru/share/p/f6ffd78d-d523-4666-9afa-35332949595d?v=147) |
| 26.09.2026 | Airflow DAG и домашнее задание | [Видео](https://www.youtube.com/watch?v=62Rd4pCWz8E) | [Видео](https://leap-platform.ru/share/p/f6ffd78d-d523-4666-9afa-35332949595d?v=195) |
| 28.09.2026 | MLOps стек: MLflow, Airflow, Celery | [Видео](https://www.youtube.com/watch?v=ChEAXd2CiXs) | [Видео](https://leap-platform.ru/share/p/f6ffd78d-d523-4666-9afa-35332949595d?v=200) |
| 05.10.2026 | Airflow: обучение, инференс и мониторинг | [Видео](https://www.youtube.com/watch?v=Ik8UrCZCvME) | [Видео](https://leap-platform.ru/share/p/f6ffd78d-d523-4666-9afa-35332949595d?v=268) |
| 19.10.2026 | Оптимизация и развертывание моделей | [Видео](https://www.youtube.com/watch?v=GQTBo6LB1Ho) | [Видео](https://leap-platform.ru/share/p/f6ffd78d-d523-4666-9afa-35332949595d?v=431) |
| 02.11.2026 | Серверный инференс LLM и vLLM | [Видео](https://www.youtube.com/watch?v=L7-ETecarE4) | [Видео](https://leap-platform.ru/share/p/f6ffd78d-d523-4666-9afa-35332949595d?v=494) |
| 07.11.2026 | Практическое занятие по машинному обучению | [Видео](https://www.youtube.com/watch?v=IGuE1xfIQE4) | [Видео](https://leap-platform.ru/share/p/f6ffd78d-d523-4666-9afa-35332949595d?v=554) |
| 09.11.2026 | Сервер вывода Triton | [Видео](https://www.youtube.com/watch?v=TtOfoUeJDx0) | [Видео](https://leap-platform.ru/share/p/f6ffd78d-d523-4666-9afa-35332949595d?v=569) |
| 17.11.2026 | Развертывание LLM с vLLM | [Видео](https://www.youtube.com/watch?v=8ZuxRRYFtzM) | [Видео](https://leap-platform.ru/share/p/f6ffd78d-d523-4666-9afa-35332949595d?v=667) |
| 13.12.2026 | Разработка агента поддержки с RAG | [Видео](https://www.youtube.com/watch?v=VqV4OAoeQzo) | [Видео](https://leap-platform.ru/share/p/f6ffd78d-d523-4666-9afa-35332949595d?v=1265) |
| 13.12.2026 | Архитектура RAG-агента с харнессом | [Видео](https://www.youtube.com/watch?v=7ufHTxVUWpM) | [Видео](https://leap-platform.ru/share/p/f6ffd78d-d523-4666-9afa-35332949595d?v=1267) |

## Домашние задания

Все ДЗ — в каталоге [`hw/`](hw/).

| № | ДЗ | Преподаватель |
|---|-----|---------------|
| [01](hw/01_batch_inference/) | Батч-инференс модели | Марк Блуменау |
| [02](hw/02_realtime_nlp_cv/) | Real-time NLP / CV инференс (Triton + vLLM, автогрейдер) | Евгений Чернов |
| [03](hw/03_realtime_chat_rag/) | Real-time чат / агент / RAG с памятью в БД и векторной БД | Иван Копылов |

## Материалы курса

- [Основной репозиторий курса](https://github.com/aesedeu/mlops-course/tree/2026)
- [Материалы Марка Блуменау](https://github.com/markblumenau/mlops-lectures)
- [Практические материалы по Airflow](https://github.com/markblumenau/mlops-lectures/tree/main/02-airflow)
- [ДЗ-1: Batch Inference](https://github.com/markblumenau/mlops-hw-1-base)
- [ДЗ-2: Real-time NLP / CV Inference](https://github.com/aesedeu/mlops-course/tree/2026/hw/02_realtime_nlp_cv/student_template)
- [ДЗ-3: Real-time Chat / Agent / RAG](https://github.com/KissOfTheVoid/mlops-hw-3-base)