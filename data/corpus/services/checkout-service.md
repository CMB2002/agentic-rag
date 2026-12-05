# Checkout Service

The **Checkout Service** orchestrates order placement for the Northwind storefront. It is owned by the **Storefront** team.

## Dependencies

Checkout calls three downstream services synchronously: the **Payments Gateway** to authorize the card, the **Risk Engine** to obtain a fraud score before authorization, and the **Inventory Service** to reserve stock for each line item.

If any dependency times out after 800 ms, checkout returns error CHK-504 and the customer is asked to try again.

## Service level objectives

The availability SLO is 99.95% of checkout requests succeeding over a rolling 28 days. The latency SLO is a p99 below 400 ms.
