# Notification Service

The **Notification Service** sends order emails, SMS and push notifications. It is owned by the **Messaging** team.

## Rate limits

Each tenant may send at most 50 messages per second. Excess messages are queued, never dropped.

## Providers

Email is delivered through MailRelay and SMS through TextBridge. If TextBridge fails, SMS messages fall back to email.

## Retention

Delivery receipts are kept for 30 days.
