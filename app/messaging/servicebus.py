"""Azure Service Bus bus. `azure-servicebus` is imported lazily so the package
is only required when broker=servicebus. Failed messages go to the native DLQ."""
import asyncio
import json
import logging

from app.messaging.base import Handler, MessageBus

log = logging.getLogger(__name__)


def _sdk():
    try:
        from azure.servicebus import ServiceBusMessage
        from azure.servicebus.aio import ServiceBusClient
    except ImportError as exc:
        raise RuntimeError("broker=servicebus requires the azure-servicebus package "
                           "(pip install azure-servicebus)") from exc
    return ServiceBusClient, ServiceBusMessage


class ServiceBusBus(MessageBus):
    def __init__(self, connection_string: str) -> None:
        if not connection_string:
            raise ValueError("TRP_SERVICEBUS_CONNECTION_STRING is required for broker=servicebus")
        self.connection_string = connection_string
        self._client = None
        self._senders: dict = {}

    async def connect(self) -> None:
        if self._client is None:
            client_cls, _ = _sdk()
            self._client = client_cls.from_connection_string(self.connection_string)

    async def close(self) -> None:
        for sender in self._senders.values():
            await sender.close()
        self._senders.clear()
        if self._client is not None:
            await self._client.close()
            self._client = None

    async def publish(self, queue: str, payload: dict) -> None:
        await self.connect()
        _, message_cls = _sdk()
        sender = self._senders.get(queue)
        if sender is None:
            sender = self._senders[queue] = self._client.get_queue_sender(queue_name=queue)
        await sender.send_messages(message_cls(json.dumps(payload, default=str),
                                               content_type="application/json"))

    async def consume(self, queue: str, handler: Handler, concurrency: int) -> None:
        await self.connect()
        slots = asyncio.Semaphore(max(1, concurrency))
        inflight: set[asyncio.Task] = set()

        async with self._client.get_queue_receiver(
                queue_name=queue, prefetch_count=max(1, concurrency)) as receiver:

            async def process(msg) -> None:
                try:
                    await handler(json.loads(str(msg)))
                    await receiver.complete_message(msg)
                except Exception as exc:  # noqa: BLE001
                    log.exception("handler failed on %s; dead-lettering", queue)
                    try:
                        await receiver.dead_letter_message(
                            msg, reason="HandlerError", error_description=str(exc)[:1024])
                    except Exception:  # noqa: BLE001
                        log.exception("dead_letter_message failed")
                finally:
                    slots.release()

            try:
                while True:
                    await slots.acquire()
                    batch = await receiver.receive_messages(max_message_count=1, max_wait_time=5)
                    if not batch:
                        slots.release()
                        continue
                    task = asyncio.create_task(process(batch[0]))
                    inflight.add(task)
                    task.add_done_callback(inflight.discard)
            finally:
                for task in list(inflight):
                    task.cancel()
