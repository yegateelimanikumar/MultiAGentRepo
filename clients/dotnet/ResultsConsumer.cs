// Consumes per-attribute results from RabbitMQ instead of polling.
// Package: RabbitMQ.Client 7.x.  Register: builder.Services.AddHostedService<ResultsConsumer>();
// Queue name = TRP_RESULTS_QUEUE (default "assessment-attribute-results"); body = AttributeResultEvent JSON.
// For Azure Service Bus use Azure.Messaging.ServiceBus' ServiceBusProcessor with the same queue/body.

using System.Text.Json;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using RabbitMQ.Client;
using RabbitMQ.Client.Events;

namespace TechRemediation.Client;

public sealed class ResultsConsumer(ILogger<ResultsConsumer> log, IConfiguration config) : BackgroundService
{
    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        var factory = new ConnectionFactory { Uri = new Uri(config["Trp:RabbitMqUrl"] ?? "amqp://guest:guest@localhost:5672/") };
        var queue = config["Trp:ResultsQueue"] ?? "assessment-attribute-results";

        await using var connection = await factory.CreateConnectionAsync(stoppingToken);
        await using var channel = await connection.CreateChannelAsync(cancellationToken: stoppingToken);
        await channel.QueueDeclareAsync(queue, durable: true, exclusive: false, autoDelete: false,
            cancellationToken: stoppingToken);
        await channel.BasicQosAsync(0, prefetchCount: 10, global: false, stoppingToken);

        var consumer = new AsyncEventingBasicConsumer(channel);
        consumer.ReceivedAsync += async (_, ea) =>
        {
            try
            {
                var evt = JsonSerializer.Deserialize<AttributeResultEvent>(ea.Body.Span, TechRemediationClient.Json)!;
                log.LogInformation("Run {RunId} attribute {AttributeId} -> {Status} (score {Score})",
                    evt.RunId, evt.AttributeId, evt.Status, evt.Recommendation?.RecommendedScore);
                // TODO: upsert into your assessment store (idempotent on RunId + AttributeId) and
                //       push to the React UI (e.g. SignalR) - NeedsReview should open a review task.
                await channel.BasicAckAsync(ea.DeliveryTag, multiple: false);
            }
            catch (Exception ex)
            {
                log.LogError(ex, "Failed to process result message");
                await channel.BasicNackAsync(ea.DeliveryTag, multiple: false, requeue: false);
            }
        };

        await channel.BasicConsumeAsync(queue, autoAck: false, consumer, stoppingToken);
        await Task.Delay(Timeout.Infinite, stoppingToken).ContinueWith(_ => { });
    }
}
