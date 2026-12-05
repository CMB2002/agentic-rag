# Search Service

The **Search Service** powers product search and autocomplete. It is owned by the **Discovery** team.

## Indexing

The full product index is rebuilt nightly at 02:00 UTC. Price and stock changes are applied incrementally within 60 seconds by consuming the inventory.committed topic.

## Relevance

Results are ranked with BM25 followed by a learning-to-rank model that is retrained monthly.
