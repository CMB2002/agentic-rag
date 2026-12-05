# Payments Gateway

The **Payments Gateway** authorizes and captures card payments. It is owned by the **Payments** team and is in PCI DSS scope.

## Processors

Traffic goes to the primary processor, AcquireOne. A secondary processor, ClearPay, is kept warm for failover.

## Error codes

PG-402 means the card was declined by the issuer; it is never retried. PG-409 means a duplicate request was detected through its idempotency key, and the original result is returned. PG-503 means the processor is unavailable; the gateway retries twice with exponential backoff before surfacing the error to checkout.

## Idempotency

Every authorization carries an idempotency key that is stored for 24 hours, so client retries never double-charge a customer.

## Service level objectives

The availability SLO is 99.99%. The p99 authorization latency must stay below 250 ms.
