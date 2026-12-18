# Агент поддержки NimbusDesk

Агент ищет правила в документации, проверяет тариф и состояние сервисов через API, хранит историю диалогов и предпочтения пользователя. Обращение отправляется после отдельного подтверждения.

## Запуск

Запуск выполнялся на Windows с WSL2, Docker Desktop и RTX 3090 (24 ГиБ). Требуются uv, GNU Make 4+, Docker Compose и видеокарта NVIDIA. Qwen2.5-7B-Instruct работает локально через vLLM с вызовом инструментов и потоковыми ответами. Ключ внешнего API не нужен.

Необходимо открыть три терминала PowerShell в корне репозитория. В каждом перейти в каталог задания командой `Set-Location .\hw\03_realtime_chat_rag`.

| Терминал | Команда | Ожидаемый результат |
|---|---|---|
| 1 | `make init` | `Indexed 19 chunks.` |
| 1 | `(Invoke-RestMethod http://127.0.0.1:8001/v1/models).data.id` | `qwen`. Если модель еще загружается, повторить запрос позже |
| 1 | `make check` | `PASS preflight` для модели и PostgreSQL |
| 2 | `make domain` | [API NimbusDesk](http://127.0.0.1:8002/health) отвечает `{"status":"ok"}` |
| 3 | `make chat` | Доступна [документация агента](http://127.0.0.1:8000/docs) |

`make init` устанавливает зависимости из `uv.lock` в окружение Python 3.12, создает `.env`, запускает контейнеры и загружает данные в PostgreSQL. Повторный запуск перестраивает индекс pgvector и сохраняет `.env`, обращения и диалоги.

## Проверка агента

Команды выполнять в терминале 1. CLI работает от имени Alice. Сервисы в терминалах 2 и 3 оставить запущенными.

```powershell
# Team, лимит 1024 МиБ, источник [upload_limits v2]. История доступна только в том же диалоге.
$cid = [guid]::NewGuid().ToString()
uv run python -m nimbus.client --conversation $cid "Разрешен ли файл 1200 МиБ по нашему текущему тарифу?"
uv run python -m nimbus.client --conversation $cid "Какой размер файла мы обсуждали?"
uv run python -m nimbus.client --conversation "${cid}-other" "Покажи обращение T200"

# Во втором диалоге агент должен вспомнить Linux. Последняя команда удаляет предпочтение.
uv run python -m nimbus.client --conversation s1 --remember answer_style "Инструкции для Linux"
uv run python -m nimbus.client --conversation s2 "Какой формат инструкций я просил использовать?"
uv run python -m nimbus.client --conversation s2 --forget answer_style

# Проверить черновик перед отправкой.
uv run python -m nimbus.client --conversation demo "Подготовь обращение: медленно загружаются файлы."
$proposal = Read-Host "proposal_id из черновика"
$key = [guid]::NewGuid().ToString()
uv run python -m nimbus.client --conversation demo --confirm $proposal --key $key
```

У Alice нет доступа к чужому обращению T200. Повтор команды `--confirm` с теми же `$proposal` и `$key` должен вернуть тот же номер обращения.

### Потоковый ответ

```powershell
@'
import sys
import httpx
from dotenv import dotenv_values
headers = {"Authorization": "Bearer " + dotenv_values(".env")["TOKEN_ALICE"]}
body = {"conversation_id": "stream-demo", "question": sys.argv[1]}
with httpx.stream("POST", "http://127.0.0.1:8000/chat", headers=headers, json=body,
                  timeout=120, trust_env=False) as response:
    response.raise_for_status()
    for line in response.iter_lines():
        print(line, flush=True)
'@ | uv run python -X utf8 - "Есть ли сейчас проблема с загрузкой у нас?"
```

Для Alice ожидается статус `degraded` в регионе `eu` и инцидент INC-17. В потоке SSE текст приходит в событиях `delta`, вызовы инструментов видны в `tool`. Поток завершается событием `done` или `error`. По `request_id` из `start` можно найти трассу в `reports/traces/`.

## Тесты и оценка

Из 12 сценариев baseline прошел 7, candidate прошел 9. Подробный разбор приведен в [отчете](reports/REPORT.md). Для пересчета сохраненных результатов без запуска сервисов выполнить `python -m tools.metrics` из каталога задания (Python 3.12).

| Команда в терминале 1 | Результат |
|---|---|
| `make test` | `OK` и `ALL PASS`. Проверяются доступ, память, подтверждение, повторы записи, лимиты агента и обновление документов |
| `uv run python -m tools.check_lost_response` | `PASS lost_write_response_once`. Прокси обрывает ответ после записи. Повтор возвращает прежний номер обращения |
| `make dev`, затем `make eval` | Обе версии на 2 предварительных и 12 оценочных сценариях |
| `make grade` | Сравнение версий в `comparison.json` после заполнения `grades.json` |
| `make load` | По 10 запросов к candidate после прогрева при параллелизме 1 и 4 |

В baseline инструменты выбирает модель. В candidate для части вопросов первые вызовы задают правила. По умолчанию работает candidate. Для проверки baseline задать `$env:AGENT_VERSION="baseline"` перед запуском CLI или `make chat` в том же терминале.

Для тестов и оценки нужны права `CREATEDB` в PostgreSQL. После `make eval` открыть каталог из строки `Results`. Сравнить ответы с ожидаемыми фактами в поле `messages` файлов `baseline/*.json` и `candidate/*.json`. В `grades.json` заменить `null` на `true` или `false`, затем выполнить `make grade`. Повторный запуск пропускает готовые попытки.

**Параллельные диалоги и отмена.** После `make load` остановить `make chat` в терминале 3 через Ctrl+C. Там же запустить `make mock` на порту 8003. В терминале 1 выполнить `make concurrency`. Ожидаются четыре `PASS`, последний из них `PASS lock_released`.

**Остановка.** Нажать Ctrl+C в терминалах 2 и 3, затем выполнить `make stop` в терминале 1. Данные и кеш модели сохранятся.
