# Webhook Retry Policy

Failed webhook deliveries are retried up to 8 times.
Retry intervals use exponential backoff up to 30 minutes.
HTTP 2xx is treated as success and stops retries.
Customers should make webhook endpoints idempotent.
