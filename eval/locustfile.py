"""Locust load test script for Spec2Quote SSE streaming endpoint."""

from __future__ import annotations

import random
import time

from locust import HttpUser, between, task

INQUIRIES = [
    "采购 60 台 SQ-VLV-316L-DN50 SUS316L 法兰气动球阀，FOB Shanghai 报价",
    "双相钢高压闸阀 SQ-VLV-DUP-DN100 需要 30 台，FOB Qingdao",
    "采购 40 台 Inconel-625 高温针型阀 SQ-VLV-INC-DN25，FOB Shanghai",
    "询价 300 支防爆铂电阻温度传感器 SQ-SNS-PT100-M12，CIF Rotterdam",
    "请问 SQ-VLV-316L-DN50 法兰气动球阀怎么卖？",
]


class QuoteStreamUser(HttpUser):
    """Simulated B2B buyer hitting /api/v1/quote/stream."""

    wait_time = between(0.5, 1.5)

    @task(4)
    def stream_quote(self) -> None:
        inquiry = random.choice(INQUIRIES)
        t0 = time.perf_counter()
        with self.client.post(
            "/api/v1/quote/stream",
            json={"inquiry": inquiry},
            stream=True,
            catch_response=True,
            name="/api/v1/quote/stream",
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"Unexpected HTTP {resp.status_code}")
                return
            saw_done = False
            for line in resp.iter_lines(decode_unicode=True):
                if line and "done" in line:
                    saw_done = True
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if not saw_done:
                resp.failure(f"SSE stream ended without done event ({elapsed_ms:.1f}ms)")
            else:
                resp.success()

    @task(1)
    def list_products(self) -> None:
        self.client.get("/api/v1/products", name="/api/v1/products")
