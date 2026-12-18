"""Agent behavior with a scripted stream, no inference or database writes."""

import json
import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from nimbus.agent import engine
from nimbus.agent.proposals import ticket_action


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.docs = [
            {
                "source": "[upload_limits v4]",
                "text": "Team: 1536 МиБ, Business: 8192 МиБ включительно.",
            }
        ]

    def test_limit_comes_from_document(self):
        for size, expected in (("1,5 ГиБ", "проходит"), ("1537 МиБ", "превышает")):
            answer = engine.file_limit_answer(
                f"Можно загрузить файл {size} на Team?", self.docs, None
            )
            self.assertIn(expected, answer)
            self.assertIn("[upload_limits v4]", answer)

    def test_ambiguous_request_stays_with_model(self):
        for q in (
            "У нас Team. Если перейдем на Business, сможем загрузить файл 1500 МиБ?",
            "Можно загрузить файл 1500 МиБ на Business?",
            "Сколько версий файла размером 100 МиБ хранится на Team?",
            "Поместится ли на нашем тарифе файл 900 МиБ и сколько места останется?",
            "На нашем тарифе файл 1200 МиБ пройдет? А есть ли сейчас сбой загрузки?",
        ):
            with self.subTest(q=q):
                self.assertIsNone(engine.file_limit_answer(q, self.docs, "Team"))

    def test_history_does_not_force_retrieval(self):
        self.assertEqual(engine.required_tools("Какой размер файла мы обсуждали?"), [])

    def test_account_and_status(self):
        self.assertEqual(
            engine.required_tools("Мы на Team и не можем загрузить большой файл. Почему?"),
            ["get_account", "search_knowledge"],
        )
        self.assertEqual(
            engine.required_tools("У нас файл 1200 МиБ не загрузился. Есть ли сейчас сбой?"),
            ["get_account", "search_knowledge", "get_service_status"],
        )

    def test_draft_commands(self):
        self.assertEqual(ticket_action("Подготовь обращение о загрузке"), "draft")
        self.assertEqual(ticket_action("Измени текст обращения"), "edit")
        self.assertIsNone(ticket_action("Да"))


class ToolStream:
    def __init__(self, arguments):
        self.arguments = iter(arguments)
        self.chat = SimpleNamespace(completions=self)

    @asynccontextmanager
    async def stream(self, **kwargs):
        yield self

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration

    async def get_final_completion(self):
        function = SimpleNamespace(name="get_ticket", arguments=next(self.arguments))
        message = SimpleNamespace(tool_calls=[SimpleNamespace(id="call", function=function)])
        choice = SimpleNamespace(finish_reason="tool_calls", message=message)
        return SimpleNamespace(choices=[choice], usage=None)


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    async def check_error(self, arguments, code, num_calls):
        execute = AsyncMock(return_value={"status": "open"})
        with (
            patch.object(engine, "execute_tool", execute),
            self.assertRaises(engine.AgentError) as error,
        ):
            await engine.ask(
                ToolStream(arguments), None, "Статус обращения", "test", SimpleNamespace(history=[])
            )
        self.assertEqual(error.exception.code, code)
        self.assertEqual(execute.await_count, num_calls)

    async def test_repeat_with_different_json_spacing(self):
        await self.check_error(
            ['{"ticket_id":"A1"}', '{ "ticket_id": "A1" }'], "repeated_tool_call", 1
        )

    async def test_step_limit(self):
        limit = engine.AGENT["max_steps"]
        await self.check_error(
            [json.dumps({"ticket_id": f"T{i}"}) for i in range(limit)], "step_limit_exceeded", limit
        )

    async def test_invalid_json(self):
        await self.check_error(["{"], "invalid_tool_arguments", 0)
