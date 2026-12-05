# API Rate Limiting

The API gateway enforces a token-bucket limit of 100 requests per second per API key, with bursts of up to 200.

## Responses

Requests over the limit receive HTTP 429 with a Retry-After header.

## Exemptions

Internal service-to-service traffic authenticated with mutual TLS is not rate limited at the gateway.
