# Caching Strategy

Northwind uses Redis with the cache-aside pattern.

## TTLs

Product details are cached for 10 minutes and prices for 60 seconds.

## Stampede protection

TTLs include random jitter of up to 10% so that many keys do not expire at the same moment, and only one request rebuilds a missing key while the others wait.

## Targets

The product cache should keep a hit ratio above 80%.
