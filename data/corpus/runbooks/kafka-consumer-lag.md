# Runbook: Kafka Consumer Lag

The consumer lag alert fires when a consumer group is more than 10,000 messages behind for ten minutes.

## Diagnose

Check whether lag is concentrated on a few partitions. Partition skew usually means a hot key, while uniform lag usually means consumers are too slow.

## Mitigate

Scale the consumer deployment up to the number of partitions; adding consumers beyond the partition count has no effect because each partition is read by one consumer. If a poison message is blocking a partition, move it to the dead-letter topic.

## Verify

Lag should fall below 1,000 messages within 30 minutes.
