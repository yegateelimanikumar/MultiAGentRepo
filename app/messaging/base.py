"""Broker abstraction: work-queue publish/consume with dead-lettering."""
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable

Handler = Callable[[dict], Awaitable[None]]


def dlq_name(queue: str) -> str:
    return f"{queue}.dlq"


class MessageBus(ABC):
    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    async def publish(self, queue: str, payload: dict) -> None: ...

    @abstractmethod
    async def consume(self, queue: str, handler: Handler, concurrency: int) -> None:
        """Process messages until cancelled. A handler exception never stops the
        consumer: it is logged and the message is dead-lettered."""
