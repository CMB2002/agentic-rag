# Inventory Service

The **Inventory Service** tracks stock levels and reservations. It is owned by the **Fulfillment Platform** team.

## Reservations

A reservation holds stock for 15 minutes. If checkout does not confirm the order within that window, the reservation expires and the units are released back to available stock.

## Events

Every reservation publishes an event to the Kafka topic inventory.reserved. Confirmed orders publish to inventory.committed.

## Error codes

INV-404 means the SKU does not exist. INV-409 is an oversell conflict: two reservations raced for the last unit.

## Service level objectives

The availability SLO is 99.95%.
