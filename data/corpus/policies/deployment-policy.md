# Deployment Policy

## Change freeze

Production deployments are frozen during the peak season from November 20 to December 2. Only fixes for SEV1 or SEV2 incidents may be deployed during the freeze, and each needs approval from the SRE lead.

## Canary releases

Every service deploys to a 5% canary first. The canary must run for 30 minutes before full rollout.

## Rollback criteria

Roll back automatically if the canary error rate exceeds 1% or its p99 latency rises more than 20% above the baseline.

## Deploy windows

Outside the freeze, deployments are allowed Monday to Thursday between 09:00 and 16:00.
