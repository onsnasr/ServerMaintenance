"""Real local host metrics (CPU/RAM/disk/network/temperature) via psutil.

This replaces the original prototype's ``server_feature_collector.py``, which
returned 112 random floats and never actually touched the host. It powers the
dashboard's live gauges; it is intentionally separate from the RUL model,
which is trained on the C-MAPSS feature schema (see `predict.py`/`features.py`)
rather than on these five host metrics.
"""

from __future__ import annotations

import psutil


def collect_system_metrics() -> dict:
    cpu_percent = psutil.cpu_percent(interval=0.2)
    ram_percent = psutil.virtual_memory().percent
    disk_percent = psutil.disk_usage("/").percent
    net = psutil.net_io_counters()
    return {
        "cpu_percent": cpu_percent,
        "ram_percent": ram_percent,
        "disk_percent": disk_percent,
        "net_bytes_sent": net.bytes_sent,
        "net_bytes_recv": net.bytes_recv,
        "temperature_c": _read_temperature(),
    }


def _read_temperature() -> float | None:
    """Not every OS/container exposes hardware sensors; None means "unavailable",
    which the frontend renders as "N/A" rather than a misleading fake number."""
    try:
        temps = psutil.sensors_temperatures()
    except (AttributeError, NotImplementedError):
        return None
    for entries in temps.values():
        if entries:
            return entries[0].current
    return None
