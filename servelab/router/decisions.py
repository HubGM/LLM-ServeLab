from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    selected_worker_id: str
    policy: str
    candidate_count: int
    safe_reason_code: str
    decision_timestamp: float = field(default_factory=time.monotonic)
    decision_timestamp_unix: float = field(default_factory=time.time)
