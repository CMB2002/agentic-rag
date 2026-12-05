# Error Budget Policy

Each service's error budget is 100% minus its availability SLO, measured over a rolling 28 days.

## When the budget is exhausted

If a service has spent its entire error budget, feature launches for that service stop until the budget recovers, and the owning team works only on reliability fixes.

## Fast burn alerts

If a service burns 10% of its monthly budget within one hour, the on-call engineer is paged.
