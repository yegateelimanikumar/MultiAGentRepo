"""Broker factory. broker=memory returns a process-wide singleton so the API and
an embedded worker share the same queues."""
from app.config import Settings
from app.messaging.base import MessageBus

_memory_bus: MessageBus | None = None


def get_bus(settings: Settings) -> MessageBus:
    global _memory_bus
    if settings.broker == "memory":
        if _memory_bus is None:
            from app.messaging.memory import InMemoryBus
            _memory_bus = InMemoryBus()
        return _memory_bus
    if settings.broker == "rabbitmq":
        from app.messaging.rabbitmq import RabbitMQBus
        return RabbitMQBus(settings.rabbitmq_url)
    if settings.broker == "servicebus":
        from app.messaging.servicebus import ServiceBusBus
        return ServiceBusBus(settings.servicebus_connection_string or "")
    raise ValueError(f"unknown broker: {settings.broker}")


__all__ = ["MessageBus", "get_bus"]
