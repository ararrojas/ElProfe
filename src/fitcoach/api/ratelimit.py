"""Per-session fixed-window rate limit on Redis (async client): INCR + EXPIRE."""

from __future__ import annotations

import time

from redis.asyncio import Redis

from fitcoach.config import Settings


class RateLimiter:
    def __init__(self, redis: Redis, per_minute: int) -> None:
        self.redis = redis
        self.per_minute = per_minute

    @classmethod
    def from_settings(cls, settings: Settings) -> RateLimiter | None:
        if settings.rate_limit_per_minute <= 0 or settings.checkpointer != "redis":
            return None
        return cls(Redis.from_url(settings.redis_url), settings.rate_limit_per_minute)

    async def allow(self, key: str) -> bool:
        window = int(time.time() // 60)
        redis_key = f"fitcoach:ratelimit:{key}:{window}"
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.incr(redis_key)
            pipe.expire(redis_key, 70)
            count, _ = await pipe.execute()
        return int(count) <= self.per_minute

    async def close(self) -> None:
        await self.redis.aclose()
