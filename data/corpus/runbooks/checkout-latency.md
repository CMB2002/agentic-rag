# Runbook: High Checkout Latency

Use this runbook when checkout p99 latency breaches its SLO for 15 minutes.

## Step 1: Find the slow dependency

Compare the latency of the Risk Engine, Payments Gateway and Inventory Service on the checkout dashboard. Check the Risk Engine first: it is the most common culprit, especially during model rollouts.

## Step 2: Check the database pool

Checkout uses a connection pool capped at 50 connections. If more than 45 are in use, requests queue. Increase the pool only after confirming the database has headroom.

## Step 3: Check the cache

A product cache hit ratio below 80% causes extra database reads. See the caching strategy.
