# Runbook: Certificate Rotation

Service certificates for mutual TLS are valid for 90 days and are renewed automatically by cert-manager 30 days before expiry.

## Alerts

An alert fires when any certificate is within 14 days of expiry, which means automatic renewal has failed.

## Manual rotation

Delete the certificate secret to force cert-manager to reissue it, then restart the affected pods so they load the new certificate.
