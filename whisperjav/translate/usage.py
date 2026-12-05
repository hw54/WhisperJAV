from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

BEIJING_TZ = ZoneInfo("Asia/Shanghai")

# Official DeepSeek API pricing (CNY per 1,000,000 tokens) from api-docs.deepseek.com.
# Peak hours: Mon-Fri 09:00-12:00 and 14:00-18:00 Beijing Time (excluding CN statutory holidays).
# Off-peak hours: 50% of peak price (all other hours including weekends).
DEEPSEEK_PRICING_CNY_PER_1M: dict[str, dict[str, dict[str, float]]] = {
    "deepseek-flash": {
        "offpeak": {"cache_hit": 0.02, "cache_miss": 1.00, "output": 4.00},
        "peak": {"cache_hit": 0.04, "cache_miss": 2.00, "output": 8.00},
    },
    "deepseek-v4-pro": {
        "offpeak": {"cache_hit": 0.15, "cache_miss": 4.50, "output": 13.50},
        "peak": {"cache_hit": 0.30, "cache_miss": 9.00, "output": 27.00},
    },
}

# Peak intervals in minutes-of-day (Beijing Time, Mon-Fri)
DEEPSEEK_PEAK_INTERVALS_MINUTES: tuple[tuple[int, int], ...] = (
    (9 * 60, 12 * 60),   # 09:00 - 12:00
    (14 * 60, 18 * 60),  # 14:00 - 18:00
)


def _as_beijing_time(now: datetime) -> datetime:
    if now.tzinfo is None:
        return now
    return now.astimezone(BEIJING_TZ)


def is_deepseek_peak(now: datetime, *, lead_minutes: int = 0) -> bool:
    """Return True if *now* (Beijing time) falls inside DeepSeek's weekday peak billing window.

    When ``lead_minutes > 0`` (e.g. 5 min), returns True slightly before each peak block
    starts so newly dispatched multi-batch translation jobs do not spill into peak pricing.
    Weekends (Saturday=5, Sunday=6) are always off-peak.
    """
    bjt = _as_beijing_time(now)
    if bjt.weekday() >= 5:
        return False
    minute_of_day = bjt.hour * 60 + bjt.minute
    lead = max(0, int(lead_minutes))
    for start_m, end_m in DEEPSEEK_PEAK_INTERVALS_MINUTES:
        if (start_m - lead) <= minute_of_day < end_m:
            return True
    return False


def seconds_until_deepseek_offpeak(now: datetime, *, lead_minutes: int = 0) -> float:
    """Return seconds until DeepSeek exits the peak/lead-blocked window (0.0 if already off-peak)."""
    if not is_deepseek_peak(now, lead_minutes=lead_minutes):
        return 0.0
    bjt = _as_beijing_time(now)
    minute_of_day = bjt.hour * 60 + bjt.minute
    lead = max(0, int(lead_minutes))
    for start_m, end_m in DEEPSEEK_PEAK_INTERVALS_MINUTES:
        if (start_m - lead) <= minute_of_day < end_m:
            target = bjt.replace(hour=end_m // 60, minute=end_m % 60, second=0, microsecond=0)
            if target <= bjt:
                target += timedelta(days=1)
            return max(1.0, (target - bjt).total_seconds())
    return 0.0


def resolve_deepseek_pricing_tier(model: str) -> dict[str, dict[str, float]]:
    normalized = (model or "").strip().lower()
    if "pro" in normalized:
        return DEEPSEEK_PRICING_CNY_PER_1M["deepseek-v4-pro"]
    return DEEPSEEK_PRICING_CNY_PER_1M["deepseek-flash"]


def calculate_deepseek_cost_cny(
    model: str,
    *,
    cache_hit_tokens: int,
    cache_miss_tokens: int,
    output_tokens: int,
    is_peak: bool,
) -> float:
    tier = resolve_deepseek_pricing_tier(model)["peak" if is_peak else "offpeak"]
    return (
        max(0, int(cache_hit_tokens)) * tier["cache_hit"]
        + max(0, int(cache_miss_tokens)) * tier["cache_miss"]
        + max(0, int(output_tokens)) * tier["output"]
    ) / 1_000_000.0


def usage_sidecar_path(output_path: Path | str) -> Path:
    return Path(f"{output_path}.usage.json")


def parse_usage_dict(usage: Mapping[str, Any]) -> dict[str, int]:
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)

    prompt_details = usage.get("prompt_tokens_details")
    cached_from_details = (
        int(prompt_details.get("cached_tokens") or 0)
        if isinstance(prompt_details, Mapping)
        else 0
    )
    if usage.get("prompt_cache_hit_tokens") is not None:
        cache_hit_tokens = int(usage.get("prompt_cache_hit_tokens") or 0)
    else:
        cache_hit_tokens = cached_from_details

    if usage.get("prompt_cache_miss_tokens") is not None:
        cache_miss_tokens = int(usage.get("prompt_cache_miss_tokens") or 0)
    else:
        cache_miss_tokens = max(0, prompt_tokens - cache_hit_tokens)

    if prompt_tokens <= 0 and (cache_hit_tokens > 0 or cache_miss_tokens > 0):
        prompt_tokens = cache_hit_tokens + cache_miss_tokens

    completion_details = usage.get("completion_tokens_details")
    reasoning_from_details = (
        int(completion_details.get("reasoning_tokens") or 0)
        if isinstance(completion_details, Mapping)
        else 0
    )
    reasoning_tokens = int(usage.get("reasoning_tokens") or reasoning_from_details or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + output_tokens))

    return {
        "prompt_tokens": prompt_tokens,
        "cache_hit_tokens": cache_hit_tokens,
        "cache_miss_tokens": cache_miss_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
    }


@dataclass
class UsageAccumulator:
    model: str
    requests: int = 0
    peak_requests: int = 0
    offpeak_requests: int = 0
    prompt_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cost_cny: float = 0.0

    def record(
        self,
        usage: Mapping[str, Any],
        *,
        now: datetime | None = None,
        now_fn: Callable[[], datetime] = datetime.now,
    ) -> None:
        if not isinstance(usage, Mapping):
            return
        parsed = parse_usage_dict(usage)
        if parsed["total_tokens"] <= 0 and parsed["prompt_tokens"] <= 0 and parsed["output_tokens"] <= 0:
            return
        ts = now if now is not None else now_fn()
        peak = is_deepseek_peak(ts, lead_minutes=0)
        req_cost = calculate_deepseek_cost_cny(
            self.model,
            cache_hit_tokens=parsed["cache_hit_tokens"],
            cache_miss_tokens=parsed["cache_miss_tokens"],
            output_tokens=parsed["output_tokens"],
            is_peak=peak,
        )
        self.requests += 1
        if peak:
            self.peak_requests += 1
        else:
            self.offpeak_requests += 1
        self.prompt_tokens += parsed["prompt_tokens"]
        self.cache_hit_tokens += parsed["cache_hit_tokens"]
        self.cache_miss_tokens += parsed["cache_miss_tokens"]
        self.output_tokens += parsed["output_tokens"]
        self.reasoning_tokens += parsed["reasoning_tokens"]
        self.total_tokens += parsed["total_tokens"]
        self.cost_cny += req_cost

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "requests": self.requests,
            "peak_requests": self.peak_requests,
            "offpeak_requests": self.offpeak_requests,
            "prompt_tokens": self.prompt_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
            "cache_miss_tokens": self.cache_miss_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "cost_cny": round(self.cost_cny, 6),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".usage.tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> UsageAccumulator | None:
        if not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            model=str(raw.get("model") or "deepseek-flash"),
            requests=int(raw.get("requests") or 0),
            peak_requests=int(raw.get("peak_requests") or 0),
            offpeak_requests=int(raw.get("offpeak_requests") or 0),
            prompt_tokens=int(raw.get("prompt_tokens") or 0),
            cache_hit_tokens=int(raw.get("cache_hit_tokens") or 0),
            cache_miss_tokens=int(raw.get("cache_miss_tokens") or 0),
            output_tokens=int(raw.get("output_tokens") or 0),
            reasoning_tokens=int(raw.get("reasoning_tokens") or 0),
            total_tokens=int(raw.get("total_tokens") or 0),
            cost_cny=float(raw.get("cost_cny") or 0.0),
        )
