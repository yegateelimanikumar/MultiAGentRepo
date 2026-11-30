"""RabbitMQ bus (aio-pika). Durable queues, persistent messages; a message whose
handler raises is republished to `{queue}.dlq` and then acked."""
import asyncio
import json
import logging

import aio_pika

from app.messaging.base import Handler, MessageBus, dlq_name

log = logging.getLogger(__name__)


def _message(body: bytes, **headers) -> aio_pika.Message:
    return aio_pika.Message(body=body, content_type="application/json",
                            delivery_mode=aio_pika.DeliveryMode.PERSISTENT, headers=headers or None)


class RabbitMQBus(MessageBus):
    def __init__(self, url: str) -> None:
        self.url = url
        self._conn: aio_pika.abc.AbstractRobustConnection | None = None
        self._pub_channel: aio_pika.abc.AbstractChannel | None = None
        self._declared: set[str] = set()

    async def connect(self) -> None:
        if self._conn is None:
            self._conn = await aio_pika.connect_robust(self.url)
            self._pub_channel = await self._conn.channel()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = self._pub_channel = None
            self._declared.clear()

    async def publish(self, queue: str, payload: dict) -> None:
        await self.connect()
        if queue not in self._declared:
            await self._pub_channel.declare_queue(queue, durable=True)
            self._declared.add(queue)
        body = json.dumps(payload, default=str).encode()
        await self._pub_channel.default_exchange.publish(_message(body), routing_key=queue)

    async def consume(self, queue: str, handler: Handler, concurrency: int) -> None:
        await self.connect()
        channel = await self._conn.channel()
        await channel.set_qos(prefetch_count=max(1, concurrency))
        dlq = dlq_name(queue)
        await channel.declare_queue(dlq, durable=True)
        q = await channel.declare_queue(queue, durable=True)

        async def on_message(message: aio_pika.abc.AbstractIncomingMessage) -> None:
            try:
                await handler(json.loads(message.body))
            except Exception as exc:  # noqa: BLE001
                log.exception("handler failed on %s; moving message to %s", queue, dlq)
                try:
                    await channel.default_exchange.publish(
                        _message(message.body, **{"x-source-queue": queue, "x-error": str(exc)[:1024]}),
                        routing_key=dlq)
                except Exception:  # noqa: BLE001
                    log.exception("dead-letter publish failed; requeueing")
                    await message.nack(requeue=True)
                    return
            await message.ack()

        tag = await q.consume(on_message)
        try:
            await asyncio.Future()  # run until cancelled
        finally:
            try:
                await q.cancel(tag)
                await channel.close()
            except Exception:  # noqa: BLE001
                log.debug("error closing consumer channel", exc_info=True)
