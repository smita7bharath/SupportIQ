import random

from locust import HttpUser, between, task

QUERIES = [
    "How do I rotate API keys?",
    "How can I unlock an account?",
    "What is the SLA for P1 incidents?",
    "How do I update billing contacts?",
    "What are audit log retention limits?",
]


class SupportIQUser(HttpUser):
    wait_time = between(1, 3)

    @task
    def answer(self) -> None:
        self.client.post(
            "/answer",
            json={
                "query": random.choice(QUERIES),
                "top_k": 5,
                "use_reranker": False,
            },
        )
