"""Self-healing, auto-rotating free proxy pool for edge-tts.

Designed for long unattended runs (hundreds of manhwa / thousands of chapters):
- Fetches 13 live, auto-updated public proxy feeds in parallel (~15,000+ IPs),
  weighted toward high-yield SSL/fast feeds.
- Probes candidates in parallel against the real Microsoft Edge TTS WebSocket
  endpoint (`en-US-AndrewMultilingualNeural`) and keeps the fastest verified
  proxies sorted by latency.
- Persists verified proxies to a short-lived disk cache (`/tmp/edge_tts_verified_proxies.json`)
  so back-to-back manhwa jobs start instantly without re-harvesting.
- Proactively rotates every N calls to avoid per-IP throttling.
- Instantly evicts failed/throttled proxies into a cooldown deadlist and triggers
  a non-blocking background refill before the pool ever runs dry.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import random
import threading
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

log = logging.getLogger("master_pipeline")

# (name, url, sample_weight, is_json_geonode)
# Ordered & weighted by live Edge-TTS WebSocket yield benchmark.
_PROXY_SOURCES: Tuple[Tuple[str, str, int, bool], ...] = (
    (
        "proxyscrape_v2_ssl",
        "https://api.proxyscrape.com/v2/?request=displayproxies&protocol=http&timeout=3000&country=all&ssl=yes&anonymity=all",
        40,
        False,
    ),
    (
        "zloi_http",
        "https://raw.githubusercontent.com/Zloi-User/hideip.me/main/http.txt",
        30,
        False,
    ),
    (
        "proxyscrape_v4_http",
        "https://api.proxyscrape.com/v4/free-proxy-list/get?request=display_proxies&protocol=http&proxy_format=protocolipport&format=text&timeout=3000",
        25,
        False,
    ),
    (
        "monosans_http",
        "https://raw.githubusercontent.com/monosans/proxy-list/main/proxies/http.txt",
        20,
        False,
    ),
    (
        "proxifly_http",
        "https://cdn.jsdelivr.net/gh/proxifly/free-proxy-list@main/proxies/protocols/http/data.txt",
        20,
        False,
    ),
    (
        "mmpx12_http",
        "https://raw.githubusercontent.com/mmpx12/proxy-list/master/http.txt",
        15,
        False,
    ),
    (
        "thespeedx_http",
        "https://raw.githubusercontent.com/TheSpeedX/PROXY-List/master/http.txt",
        15,
        False,
    ),
    (
        "roosterkid_https",
        "https://raw.githubusercontent.com/roosterkid/openproxylist/main/HTTPS_RAW.txt",
        15,
        False,
    ),
    (
        "vakhov_http",
        "https://raw.githubusercontent.com/vakhov/fresh-proxy-list/master/http.txt",
        10,
        False,
    ),
    (
        "proxifly_https",
        "https://cdn.jsdelivr.net/gh/proxifly/free-proxy-list@main/proxies/protocols/https/data.txt",
        10,
        False,
    ),
    (
        "zloi_https",
        "https://raw.githubusercontent.com/Zloi-User/hideip.me/main/https.txt",
        10,
        False,
    ),
    (
        "sunny9577_http",
        "https://sunny9577.github.io/proxy-scraper/generated/http_proxies.txt",
        10,
        False,
    ),
    (
        "geonode_http",
        "https://proxylist.geonode.com/api/proxy-list?limit=100&page=1&sort_by=lastChecked&sort_type=desc&protocols=http,https",
        10,
        True,
    ),
)

_CACHE_PATH = Path(
    os.environ.get("RECAP_EDGE_TTS_PROXY_CACHE", "/tmp/edge_tts_verified_proxies.json")
)
_CACHE_TTL_SECONDS = float(os.environ.get("RECAP_EDGE_TTS_PROXY_CACHE_TTL", "1200"))  # 20 min


class EdgeTTSProxyPool:
    """Thread-safe, self-healing, disk-cached rotating proxy pool for Edge TTS."""

    def __init__(self) -> None:
        self.enabled: bool = (
            os.environ.get("RECAP_EDGE_TTS_PROXY_ENABLED", "1").strip().lower()
            not in ("0", "false", "no", "off")
        )
        self.rotate_every: int = max(
            10, int(os.environ.get("RECAP_EDGE_TTS_ROTATE_EVERY", "120"))
        )
        self.min_pool: int = max(
            2, int(os.environ.get("RECAP_EDGE_TTS_PROXY_MIN_POOL", "8"))
        )
        self.target_pool: int = max(
            self.min_pool, int(os.environ.get("RECAP_EDGE_TTS_PROXY_TARGET", "25"))
        )
        self.probe_batch: int = max(
            40, int(os.environ.get("RECAP_EDGE_TTS_PROXY_PROBE_BATCH", "140"))
        )
        self.dead_ttl: float = float(
            os.environ.get("RECAP_EDGE_TTS_PROXY_DEAD_TTL", "900")
        )  # 15 min
        self.min_refresh_gap: float = 20.0

        self._lock = threading.Lock()
        self._refresh_lock = threading.Lock()
        self._bg_refreshing: bool = False

        # Optional user-supplied static proxies (highest priority)
        raw_custom = os.environ.get("RECAP_EDGE_TTS_PROXIES", "").strip()
        self._custom: List[str] = [
            p.strip() for p in raw_custom.split(",") if p.strip()
        ]

        # Active verified pool
        self._pool: List[str] = list(self._custom)
        self._idx: int = 0
        self._uses_on_current: int = 0
        self._dead_until: Dict[str, float] = {}
        self._last_refresh: float = 0.0
        self._total_rotations: int = 0
        self._total_evictions: int = 0

        if self.enabled:
            self._load_disk_cache()

    def _load_disk_cache(self) -> None:
        try:
            if not _CACHE_PATH.exists():
                return
            data = json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
            ts = float(data.get("updated_at", 0.0))
            if (time.time() - ts) > _CACHE_TTL_SECONDS:
                return
            proxies = [p for p in data.get("proxies", []) if isinstance(p, str) and p]
            if proxies:
                with self._lock:
                    existing = set(self._pool)
                    for p in proxies:
                        if p not in existing:
                            self._pool.append(p)
                            existing.add(p)
                log.info(
                    "[edge-proxy] loaded %d warm verified proxies from cache",
                    len(proxies),
                )
        except Exception:
            pass

    def _save_disk_cache_locked(self) -> None:
        try:
            payload = {
                "updated_at": time.time(),
                "proxies": list(self._pool[: self.target_pool]),
            }
            tmp = _CACHE_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, _CACHE_PATH)
        except Exception:
            pass

    def _prune_dead_locked(self, now: float) -> None:
        expired = [p for p, ts in self._dead_until.items() if ts <= now]
        for p in expired:
            self._dead_until.pop(p, None)

    @staticmethod
    def _fetch_one_source(spec: Tuple[str, str, int, bool]) -> List[str]:
        name, url, weight, is_geonode = spec
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            body = urllib.request.urlopen(req, timeout=7).read().decode(
                "utf-8", "ignore"
            )
            raw_list: List[str] = []
            if is_geonode:
                for d in json.loads(body).get("data", []):
                    ip, port = d.get("ip"), d.get("port")
                    if ip and port:
                        raw_list.append(f"http://{ip}:{port}")
            else:
                for ln in body.splitlines():
                    ln = ln.strip()
                    if not ln or ln.startswith("#"):
                        continue
                    if ln.startswith(("http://", "https://", "socks5://", "socks4://")):
                        raw_list.append(ln)
                    else:
                        parts = ln.split(":")
                        if len(parts) >= 2 and parts[1].isdigit():
                            raw_list.append(f"http://{parts[0]}:{parts[1]}")
            if len(raw_list) > weight:
                return random.sample(raw_list, weight)
            return raw_list
        except Exception as exc:
            log.debug("[edge-proxy] source %s fetch failed: %s", name, exc)
            return []

    def _fetch_candidates(self) -> List[str]:
        candidates: List[str] = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            for chunk in ex.map(self._fetch_one_source, _PROXY_SOURCES):
                candidates.extend(chunk)
        seen = set()
        unique: List[str] = []
        for c in candidates:
            if c not in seen:
                seen.add(c)
                unique.append(c)
        random.shuffle(unique)
        return unique

    @staticmethod
    async def _probe_one(proxy: str) -> Tuple[str, bool, float]:
        import edge_tts

        t0 = time.monotonic()
        try:
            comm = edge_tts.Communicate(
                "Ok.",
                "en-US-AndrewMultilingualNeural",
                proxy=proxy,
                connect_timeout=4,
                receive_timeout=5,
            )
            async for chunk in comm.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    return (proxy, True, time.monotonic() - t0)
            return (proxy, False, time.monotonic() - t0)
        except Exception:
            return (proxy, False, time.monotonic() - t0)

    async def _probe_batch_async(self, candidates: List[str]) -> List[Tuple[str, float]]:
        sem = asyncio.Semaphore(45)

        async def _bounded(p: str) -> Tuple[str, bool, float]:
            async with sem:
                try:
                    return await asyncio.wait_for(self._probe_one(p), timeout=5.0)
                except asyncio.TimeoutError:
                    return (p, False, 5.0)

        results = await asyncio.gather(*(_bounded(p) for p in candidates))
        ok = [(p, dt) for (p, good, dt) in results if good]
        ok.sort(key=lambda x: x[1])
        return ok

    def _trigger_bg_refresh(self) -> None:
        with self._lock:
            if self._bg_refreshing:
                return
            if (time.time() - self._last_refresh) < self.min_refresh_gap:
                return
            self._bg_refreshing = True

        def _worker() -> None:
            try:
                self.refresh(force=False)
            finally:
                with self._lock:
                    self._bg_refreshing = False

        threading.Thread(target=_worker, name="edge-proxy-refill", daemon=True).start()

    def refresh(self, force: bool = False) -> int:
        """Harvest and verify fresh Edge-TTS-capable proxies. Returns pool size."""
        if not self.enabled:
            return 0
        with self._refresh_lock:
            now = time.time()
            with self._lock:
                self._prune_dead_locked(now)
                if not force and len(self._pool) >= self.target_pool:
                    return len(self._pool)
                if not force and (now - self._last_refresh) < self.min_refresh_gap:
                    return len(self._pool)
                skip = set(self._pool) | set(self._dead_until.keys())

            t0 = time.monotonic()
            all_cands = [c for c in self._fetch_candidates() if c not in skip]
            sample = all_cands[: self.probe_batch]
            if not sample:
                with self._lock:
                    self._last_refresh = time.time()
                    return len(self._pool)

            try:
                verified = asyncio.run(self._probe_batch_async(sample))
            except RuntimeError:
                out: List[Tuple[str, float]] = []

                def _runner() -> None:
                    out.extend(asyncio.run(self._probe_batch_async(sample)))

                th = threading.Thread(target=_runner, daemon=True)
                th.start()
                th.join(timeout=25)
                verified = out

            slots = max(1, self.target_pool - len(self._pool))
            added = [p for (p, _) in verified[: max(slots, 10)]]
            elapsed = time.monotonic() - t0
            with self._lock:
                self._last_refresh = time.time()
                existing = set(self._pool)
                for p in added:
                    if p not in existing:
                        self._pool.append(p)
                        existing.add(p)
                if self._pool:
                    self._idx %= len(self._pool)
                pool_len = len(self._pool)
                if added:
                    self._save_disk_cache_locked()

            if added:
                fastest = verified[0][1] if verified else 0.0
                log.info(
                    "[edge-proxy] harvested %d/%d verified proxies from %d feeds in %.1fs "
                    "(fastest %.2fs, pool=%d)",
                    len(added),
                    len(sample),
                    len(_PROXY_SOURCES),
                    elapsed,
                    fastest,
                    pool_len,
                )
            else:
                log.warning(
                    "[edge-proxy] harvest found 0 working proxies out of %d in %.1fs (pool=%d)",
                    len(sample),
                    elapsed,
                    pool_len,
                )
            return pool_len

    def acquire(self, exclude: Optional[set] = None) -> Optional[str]:
        """Return the next proxy URL to use, or None for direct connection."""
        if not self.enabled:
            return None

        need_sync_refresh = False
        need_bg_refresh = False
        with self._lock:
            sz = len(self._pool)
            if sz == 0:
                need_sync_refresh = True
            elif sz < self.min_pool:
                need_bg_refresh = True

        if need_sync_refresh:
            self.refresh(force=False)
        elif need_bg_refresh:
            self._trigger_bg_refresh()

        with self._lock:
            if not self._pool:
                return None

            # Spread concurrent workers round-robin across distinct healthy proxies
            # so 6 parallel threads never hammer a single free proxy IP at once.
            n = len(self._pool)
            start_idx = self._idx
            for offset in range(n):
                pos = (start_idx + offset) % n
                cand = self._pool[pos]
                if not exclude or cand not in exclude:
                    self._idx = (pos + 1) % n
                    self._uses_on_current += 1
                    self._total_rotations += 1
                    return cand
            return None

    def report_success(self, proxy: Optional[str]) -> None:
        if not proxy or not self.enabled:
            return
        with self._lock:
            self._dead_until.pop(proxy, None)

    def report_failure(self, proxy: Optional[str]) -> None:
        if not proxy or not self.enabled:
            return
        should_refill = False
        with self._lock:
            self._dead_until[proxy] = time.time() + self.dead_ttl
            if proxy in self._pool:
                pos = self._pool.index(proxy)
                self._pool.pop(pos)
                self._total_evictions += 1
                if self._pool:
                    self._idx = pos % len(self._pool)
                else:
                    self._idx = 0
                self._uses_on_current = 0
                self._save_disk_cache_locked()
                should_refill = len(self._pool) < self.min_pool
                log.info(
                    "[edge-proxy] evicted failed proxy %s (remaining=%d, evictions=%d)",
                    proxy,
                    len(self._pool),
                    self._total_evictions,
                )
        if should_refill:
            self._trigger_bg_refresh()

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "pool_size": len(self._pool),
                "uses_on_current": self._uses_on_current,
                "rotations": self._total_rotations,
                "evictions": self._total_evictions,
                "dead_cached": len(self._dead_until),
            }


_POOL_SINGLETON: Optional[EdgeTTSProxyPool] = None
_POOL_LOCK = threading.Lock()


def get_edge_proxy_pool() -> EdgeTTSProxyPool:
    global _POOL_SINGLETON
    with _POOL_LOCK:
        if _POOL_SINGLETON is None:
            _POOL_SINGLETON = EdgeTTSProxyPool()
        return _POOL_SINGLETON
