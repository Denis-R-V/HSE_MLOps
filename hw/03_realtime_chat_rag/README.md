# Агент поддержки NimbusDesk

Агент проверяет тариф и состояние сервисов через HTTP API, ищет правила в документации и запоминает предпочтения пользователя. Обращение отправляется только после явного подтверждения в CLI.

[Отчет](reports/REPORT.md) · [Сравнение версий](reports/eval_run/comparison.json) · [Нагрузка](reports/load_candidate_0c31c39d/summary.json) · [Задание](ASSIGNMENT.md)

## Запуск из чистого клона

Нужны Docker Compose с доступом к NVIDIA GPU, uv и GNU Make 4+. Стенд проверялся на Windows с Docker Desktop, WSL2 и RTX 3090 24 ГиБ. При первом запуске скачиваются образы и веса моделей. Ключ внешнего LLM-провайдера не нужен.

Во всех терминалах PowerShell перейдите из корня репозитория в `hw/03_realtime_chat_rag`. Выполните шаги по порядку.

| Терминал | Команда | Когда переходить дальше |
|---|---|---|
| 1 (рабочий) | `make init` | Создан индекс из 19 фрагментов |
| 1 (рабочий) | `(Invoke-RestMethod http://127.0.0.1:8001/v1/models).data.id` | Появилось `qwen`. Пока загружаются веса, повторите проверку позже |
| 2 (предметный API) | `make domain` | [Сервис на 8002](http://127.0.0.1:8002/health) отвечает `ok` |
| 3 (агент) | `make chat` | Открывается [документация на 8000](http://127.0.0.1:8000/docs) |
| 1 (рабочий) | `make check` | Видно `PASS preflight` для модели и PostgreSQL |

`make init` создает окружение Python 3.12 и устанавливает зависимости из [uv.lock](uv.lock), создает отсутствующий `.env` со случайными секретами, запускает [контейнеры](compose.yaml), применяет [схему](nimbus/storage/schema.sql) и загружает [данные](data/). Повторный запуск сохраняет созданные обращения и перестраивает индекс. Не добавляйте `.env` в Git.

## Проверка агента

Примеры рассчитаны на терминал 1 и тестовую учетную запись Alice. Каждый запуск CLI создает новый процесс. Счетчик `history_messages` в трех вызовах ниже должен показать 0, 2 и 0.

```powershell
$cid = [guid]::NewGuid().ToString()
uv run python -m nimbus.client --conversation $cid "Разрешен ли файл 1200 МиБ по нашему текущему тарифу?"
uv run python -m nimbus.client --conversation $cid "Какой размер файла мы обсуждали?"
uv run python -m nimbus.client --conversation "$cid-other" "Покажи обращение T200"
```

Первый ответ должен содержать тариф Team, лимит 1024 МиБ и источник `[upload_limits v2]`. В новом диалоге история пуста, содержимое чужого обращения T200 недоступно.

**Память между диалогами.** В новом диалоге агент должен вспомнить предпочтение. Последняя команда удаляет этот факт.

```powershell
uv run python -m nimbus.client --conversation s1 --remember answer_style "Краткие инструкции в три пункта"
uv run python -m nimbus.client --conversation s2 "Какой формат инструкций я просил использовать?"
uv run python -m nimbus.client --conversation s2 --forget answer_style
```

**Создание обращения.** Проверьте черновик и скопируйте его `proposal_id`. Повтор последней команды с теми же переменными вернет тот же `ticket_id`. Изменение черновика отменяет предыдущее предложение.

```powershell
uv run python -m nimbus.client --conversation demo "Подготовь обращение: медленно загружаются файлы."
$proposal = Read-Host "proposal_id"
$key = [guid]::NewGuid().ToString()
uv run python -m nimbus.client --conversation demo --confirm $proposal --key $key
```

**Потоковый ответ.** Через `POST /chat` можно задавать вопросы. Управление памятью и подтверждение обращений доступны в CLI.

```powershell
@'
import sys
import httpx
from dotenv import dotenv_values
token = dotenv_values(".env")["TOKEN_ALICE"]
body = {"conversation_id": "stream-demo", "question": sys.argv[1]}
with httpx.stream("POST", "http://127.0.0.1:8000/chat", json=body,
                  headers={"Authorization": f"Bearer {token}"}, timeout=120, trust_env=False) as r:
    r.raise_for_status()
    for line in r.iter_lines():
        print(line, flush=True)
'@ | uv run python -X utf8 - "Какой у нас тариф?"
```

Событие `start` содержит `request_id`. Текст приходит в `delta`. Вызовы инструментов и расход токенов отражены в `tool_start`, `tool` и `usage`. Поток завершается `done` или `error`. Второй одновременный запрос в тот же диалог получает HTTP 409. [Трассы](reports/traces/) сохраняются по `request_id`.

## Тесты и эксперимент

| Команда | Что проверяет |
|---|---|
| `make test` | Доступ, память, подтверждение, потерю ответа, повторную загрузку и обновление документа. Ожидается `ALL PASS` |
| `make mock` в отдельном терминале, затем `make concurrency` в терминале 1 | Конфликт, параллельность, отмену и освобождение блокировки. Имитатор на 8003 после теста остановите через Ctrl+C |
| `make dev`, затем `make eval` | Обе версии на 2 предварительных и 12 оценочных сценариях |
| `make grade` | Сводное сравнение с учетом ручной разметки |
| `make load` | Для candidate по 10 запросов после прогрева при параллелизме 1 и 4 |

`make test` и `make eval` создают временную базу PostgreSQL, поэтому роли требуется `CREATEDB`. Сохраненные попытки пропускаются. Для нового прогона в отдельной копии проекта переименуйте `reports/dev_run` и `reports/eval_run` до запуска. После `make eval` проверьте ответы в `reports/eval_run/review.md` и заполните `grades.json` в той же папке перед `make grade`.

По умолчанию работает `candidate`. Для ручного сравнения задайте `$env:AGENT_VERSION="baseline"` или `$env:AGENT_VERSION="candidate"` в терминале, где запускаете CLI или `make chat`. Уже запущенный сервер нужно перезапустить.

**Остановка.** Нажмите Ctrl+C в терминалах 2 и 3, затем выполните `make stop` в терминале 1. Данные PostgreSQL и кеш модели останутся в Docker volumes.
