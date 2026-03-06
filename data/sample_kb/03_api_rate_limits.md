# API Rate Limits

The public API enforces 120 requests per minute per API key.
Burst traffic above limit returns HTTP 429 with a Retry-After header.
Clients should implement exponential backoff and jitter.
Contact support for sustained high-throughput use cases.
