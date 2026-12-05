# Runbook: Payments Processor Outage

Use this runbook when PG-503 errors exceed 2% of authorizations for five minutes.

## Step 1: Confirm

Check the processor status page and the Payments Gateway dashboard. Confirm that the errors are PG-503 and not PG-402 declines.

## Step 2: Fail over

Enable the feature flag payments.failover.enabled to route traffic to the secondary processor, ClearPay. Failover takes effect within 60 seconds.

## Step 3: Communicate

Declare an incident according to the incident severity policy and post updates in #incident-war-room every 30 minutes.

## Step 4: Fail back

After the primary processor has been healthy for 30 minutes, disable the flag to fail back.
