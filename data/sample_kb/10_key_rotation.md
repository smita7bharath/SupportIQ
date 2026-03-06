# API Key Rotation

API keys should be rotated every 90 days.
Create a new key before revoking the old key to avoid downtime.
Store keys in a secrets manager and never in source code.
Compromised keys must be revoked immediately.
