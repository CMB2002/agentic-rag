# Risk Engine

The **Risk Engine** produces a fraud score between 0 and 1000 for each order. It is owned by the **Trust & Safety** team.

## Scoring

Orders scoring above 850 are blocked, and scores between 600 and 850 go to manual review. The gradient-boosted model is retrained every Monday on the previous 90 days of labelled chargebacks.

## Degraded mode

If the model server is unhealthy, the Risk Engine falls back to rules: orders under $200 are allowed and larger orders are sent to manual review.

## Service level objectives

The availability SLO is 99.9%. The p99 scoring latency must stay below 120 ms.
