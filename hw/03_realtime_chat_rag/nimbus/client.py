import argparse
import asyncio
from uuid import UUID

import httpx
from dotenv import dotenv_values
from fastapi import HTTPException

from nimbus.agent.engine import AgentError, ask
from nimbus.agent.history import chat_turn
from nimbus.agent.proposals import confirm_proposal, draft_from_message, ticket_action
from nimbus.config import AGENT, domain_url, model_client


async def main():
    parser = argparse.ArgumentParser()

    actions = parser.add_mutually_exclusive_group(required=True)

    actions.add_argument("question", nargs="?")
    actions.add_argument("--confirm", type=UUID)
    actions.add_argument("--remember", nargs=2, metavar=("KEY", "VALUE"))
    actions.add_argument("--forget", metavar="KEY")
    actions.add_argument("--recall", metavar="QUERY")

    parser.add_argument("--conversation", default="s1")
    parser.add_argument("--key")

    args = parser.parse_args()

    if args.key and not args.confirm:
        parser.error("--key используется только с --confirm")

    token = dotenv_values(".env")["TOKEN_ALICE"]
    cid = args.conversation

    if args.remember or args.forget is not None or args.recall is not None:
        from nimbus.agent.memory import forget, recall, remember

        if args.remember:
            print("Сохранено", remember(token, *args.remember))

        elif args.forget is not None:
            print("Удалено" if forget(token, args.forget) else "Факт не найден")

        else:
            print(recall(token, args.recall))

        return

    if args.confirm:
        key = args.key or f"confirm-{args.confirm.hex}"

        ticket_id = await asyncio.to_thread(
            confirm_proposal,
            token,
            cid,
            args.confirm,
            key,
        )

        print(f"Обращение: {ticket_id}")
        return

    question = args.question.strip()

    action = ticket_action(question)
    async with model_client() as llm:
        if action:
            print(await draft_from_message(llm, token, cid, question, action == "edit"))
            return

        async with httpx.AsyncClient(
            base_url=domain_url(),
            headers={"Authorization": f"Bearer {token}"},
            trust_env=False,
            timeout=AGENT["domain_timeout"],
        ) as domain:
            async with chat_turn(token, cid, question) as turn:
                print(f"request_id={turn.request_id}")
                print(f"history_messages={len(turn.history)}")

                turn.answer = await ask(
                    llm,
                    domain,
                    question,
                    token,
                    turn,
                )

            print(turn.answer)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except AgentError as exc:
        raise SystemExit(exc.code) from exc
    except HTTPException as exc:
        raise SystemExit(f"{exc.status_code}: {exc.detail}") from exc
