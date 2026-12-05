# Event-Driven Architecture

Services communicate asynchronously through Kafka.

## Outbox pattern

Services write events to an outbox table in the same database transaction as the state change, and a relay publishes them to Kafka. This guarantees that an event is published if and only if the change is committed.

## Idempotent consumers

Consumers must tolerate duplicate delivery. Each event carries an event ID, and consumers record processed IDs for 7 days.

## Schemas

All event schemas are registered in the schema registry and must stay backward compatible.
