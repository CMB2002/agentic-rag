# Auth Service

The **Auth Service** issues OAuth 2.0 tokens for customers and internal services. It is owned by the **Identity** team.

## Tokens

Access tokens are JWTs that expire after 15 minutes. Refresh tokens are valid for 30 days and are rotated on every use.

## Service-to-service authentication

Internal calls use mutual TLS with certificates issued by the platform certificate authority.

## Lockout

Five failed login attempts lock a customer account for 30 minutes.
