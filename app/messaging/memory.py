"""In-process bus (dev / tests): one asyncio.Queue per queue name."""
import asyncio
import logging
from collections import defaultdict

from app.messaging.base import Handler, MessageBus, dlq_name

log = logging.getLogger(__name__)


class InMemoryBus(MessageBus):
    def __init__(self) -> None:
        self.queues: defaultdict[str, asyncio.Queue] = defaultdict(asyncio.Queue)

    async def connect(self) -> None:
        pass

    async def close(self) -> None:
        # asyncio.Queue binds to the loop that first uses it; drop the queues so a
        # new app lifespan (new event loop, e.g. each TestClient) starts clean.
        self.queues = defaultdict(asyncio.Queue)

    async def publish(self, queue: str, payload: dict) -> None:
        await self.queues[queue].put(payload)

    async def consume(self, queue: str, handler: Handler, concurrency: int) -> None:
        q = self.queues[queue]

        async def loop() -> None:
            while True:
                payload = await q.get()
                try:
                    await handler(payload)
                except Exception:  # noqa: BLE001
                    log.exception("handler failed on %s; dead-lettering", queue)
                    await self.queues[dlq_name(queue)].put(payload)
                finally:
                    q.task_done()

        async with asyncio.TaskGroup() as tg:
            for _ in range(max(1, concurrency)):
                tg.create_task(loop())
