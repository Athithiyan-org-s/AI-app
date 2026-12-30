"""
Observability and Metrics for ThinkFrame AI.

Metrics collection, dashboard data, and performance monitoring.
"""

from __future__ import annotations
import time
import threading
import json
import statistics
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable
from contextlib import contextmanager
from .config import Config


class MetricType(Enum):
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    TIMER = "timer"


@dataclass
class MetricPoint:
    """Single metric data point."""
    name: str
    value: float
    labels: Dict[str, str] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    metric_type: MetricType = MetricType.GAUGE


@dataclass
class TimerContext:
    """Context manager for timing operations."""
    name: str
    labels: Dict[str, str]
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None

    @property
    def duration_ms(self) -> float:
        end = self.end_time or time.time()
        return (end - self.start_time) * 1000

    def stop(self) -> float:
        self.end_time = time.time()
        return self.duration_ms


class MetricsCollector:
    """Collect and aggregate metrics."""

    def __init__(self, max_points: int = 10000):
        self.max_points = max_points
        self._points: deque = deque(maxlen=max_points)
        self._counters: Dict[str, float] = defaultdict(float)
        self._gauges: Dict[str, float] = {}
        self._histograms: Dict[str, List[float]] = defaultdict(list)
        self._lock = threading.RLock()

    def record(self, point: MetricPoint) -> None:
        """Record a metric point."""
        with self._lock:
            self._points.append(point)

            if point.metric_type == MetricType.COUNTER:
                key = self._make_key(point.name, point.labels)
                self._counters[key] += point.value
            elif point.metric_type == MetricType.GAUGE:
                key = self._make_key(point.name, point.labels)
                self._gauges[key] = point.value
            elif point.metric_type in (MetricType.HISTOGRAM, MetricType.TIMER):
                key = self._make_key(point.name, point.labels)
                self._histograms[key].append(point.value)
                # Keep only recent values
                if len(self._histograms[key]) > 1000:
                    self._histograms[key] = self._histograms[key][-1000:]

    def increment(self, name: str, value: float = 1.0, labels: Dict[str, str] = None) -> None:
        """Increment a counter."""
        self.record(MetricPoint(
            name=name,
            value=value,
            labels=labels or {},
            metric_type=MetricType.COUNTER,
        ))

    def gauge(self, name: str, value: float, labels: Dict[str, str] = None) -> None:
        """Set a gauge value."""
        self.record(MetricPoint(
            name=name,
            value=value,
            labels=labels or {},
            metric_type=MetricType.GAUGE,
        ))

    def histogram(self, name: str, value: float, labels: Dict[str, str] = None) -> None:
        """Record a histogram value."""
        self.record(MetricPoint(
            name=name,
            value=value,
            labels=labels or {},
            metric_type=MetricType.HISTOGRAM,
        ))

    def timer(self, name: str, labels: Dict[str, str] = None) -> TimerContext:
        """Create a timer context."""
        return TimerContext(name=name, labels=labels or {})

    def record_timer(self, timer: TimerContext) -> None:
        """Record a completed timer."""
        self.record(MetricPoint(
            name=timer.name,
            value=timer.duration_ms,
            labels=timer.labels,
            metric_type=MetricType.TIMER,
        ))

    @contextmanager
    def time(self, name: str, labels: Dict[str, str] = None):
        """Context manager for timing."""
        timer = self.timer(name, labels)
        try:
            yield timer
        finally:
            timer.stop()
            self.record_timer(timer)

    def get_counter(self, name: str, labels: Dict[str, str] = None) -> float:
        """Get counter value."""
        key = self._make_key(name, labels or {})
        with self._lock:
            return self._counters.get(key, 0.0)

    def get_gauge(self, name: str, labels: Dict[str, str] = None) -> Optional[float]:
        """Get gauge value."""
        key = self._make_key(name, labels or {})
        with self._lock:
            return self._gauges.get(key)

    def get_histogram_stats(self, name: str, labels: Dict[str, str] = None) -> Dict[str, float]:
        """Get histogram statistics."""
        key = self._make_key(name, labels or {})
        with self._lock:
            values = self._histograms.get(key, [])

        if not values:
            return {}

        sorted_values = sorted(values)
        return {
            "count": len(values),
            "sum": sum(values),
            "min": min(values),
            "max": max(values),
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "p50": self._percentile(sorted_values, 50),
            "p90": self._percentile(sorted_values, 90),
            "p95": self._percentile(sorted_values, 95),
            "p99": self._percentile(sorted_values, 99),
            "stddev": statistics.stdev(values) if len(values) > 1 else 0.0,
        }

    def get_recent_points(self, name: str = None, since: float = None, limit: int = 100) -> List[MetricPoint]:
        """Get recent metric points."""
        with self._lock:
            points = list(self._points)

        if name:
            points = [p for p in points if p.name == name]
        if since:
            points = [p for p in points if p.timestamp >= since]

        return points[-limit:]

    def _make_key(self, name: str, labels: Dict[str, str]) -> str:
        if not labels:
            return name
        label_str = ",".join(f"{k}={v}" for k, v in sorted(labels.items()))
        return f"{name}{{{label_str}}}"

    def _percentile(self, sorted_values: List[float], percentile: float) -> float:
        if not sorted_values:
            return 0.0
        index = int(len(sorted_values) * percentile / 100)
        return sorted_values[min(index, len(sorted_values) - 1)]

    def export_prometheus(self) -> str:
        """Export metrics in Prometheus format."""
        lines = []
        with self._lock:
            for key, value in self._counters.items():
                lines.append(f"# TYPE {key} counter")
                lines.append(f"{key} {value}")

            for key, value in self._gauges.items():
                lines.append(f"# TYPE {key} gauge")
                lines.append(f"{key} {value}")

            for key, values in self._histograms.items():
                if values:
                    stats = self.get_histogram_stats(key.split("{")[0], {})
                    lines.append(f"# TYPE {key} summary")
                    lines.append(f'{key}_count {stats.get("count", 0)}')
                    lines.append(f'{key}_sum {stats.get("sum", 0)}')

        return "\n".join(lines)


class PerformanceMonitor:
    """Monitor system and inference performance."""

    def __init__(self, collector: MetricsCollector):
        self.collector = collector
        self._monitoring = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._interval = 5.0  # seconds

    def start(self, interval: float = 5.0) -> None:
        """Start background monitoring."""
        self._interval = interval
        self._monitoring = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()

    def stop(self) -> None:
        """Stop background monitoring."""
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)

    def _monitor_loop(self) -> None:
        while self._monitoring:
            try:
                self._collect_system_metrics()
            except Exception:
                pass
            time.sleep(self._interval)

    def _collect_system_metrics(self) -> None:
        """Collect system metrics."""
        # CPU and memory
        try:
            import psutil
            process = psutil.Process()

            self.collector.gauge("process.cpu_percent", process.cpu_percent())
            self.collector.gauge("process.memory_mb", process.memory_info().rss / (1024 * 1024))
            self.collector.gauge("process.threads", process.num_threads())

            # System
            self.collector.gauge("system.cpu_percent", psutil.cpu_percent())
            self.collector.gauge("system.memory_percent", psutil.virtual_memory().percent)
            self.collector.gauge("system.disk_percent", psutil.disk_usage("/").percent)
        except Exception:
            pass

        # GPU
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)

            self.collector.gauge("gpu.memory_used_mb", mem.used / (1024 * 1024))
            self.collector.gauge("gpu.memory_free_mb", mem.free / (1024 * 1024))
            self.collector.gauge("gpu.memory_percent", (mem.used / mem.total) * 100)
            self.collector.gauge("gpu.utilization_percent", util.gpu)
        except Exception:
            pass


class InferenceTracker:
    """Track inference-specific metrics."""

    def __init__(self, collector: MetricsCollector):
        self.collector = collector

    def record_generation(
        self,
        model: str,
        task_type: str,
        tokens_generated: int,
        duration_ms: float,
        success: bool,
        error: str = None,
    ) -> None:
        """Record a generation request."""
        labels = {"model": model, "task_type": task_type}

        self.collector.increment("inference.requests_total", 1.0, labels)
        self.collector.increment("inference.tokens_total", tokens_generated, labels)
        self.collector.histogram("inference.duration_ms", duration_ms, labels)
        self.collector.histogram("inference.tokens_per_request", tokens_generated, labels)

        if success:
            self.collector.increment("inference.success_total", 1.0, labels)
            tokens_per_sec = (tokens_generated / duration_ms) * 1000 if duration_ms > 0 else 0
            self.collector.histogram("inference.tokens_per_sec", tokens_per_sec, labels)
        else:
            self.collector.increment("inference.errors_total", 1.0, {**labels, "error": error or "unknown"})

    def record_routing(
        self,
        from_model: str,
        to_model: str,
        reason: str,
    ) -> None:
        """Record a model routing decision."""
        self.collector.increment("routing.changes_total", 1.0, {
            "from": from_model,
            "to": to_model,
            "reason": reason,
        })

    def record_verification(
        self,
        check_name: str,
        passed: bool,
        auto_corrected: bool = False,
    ) -> None:
        """Record a verification check result."""
        labels = {"check": check_name}
        self.collector.increment("verification.checks_total", 1.0, labels)

        if passed:
            self.collector.increment("verification.passed_total", 1.0, labels)
        else:
            self.collector.increment("verification.failed_total", 1.0, labels)

        if auto_corrected:
            self.collector.increment("verification.auto_corrected_total", 1.0, labels)

    def record_memory_operation(
        self,
        operation: str,
        layer: str,
        duration_ms: float,
        success: bool,
    ) -> None:
        """Record a memory operation."""
        labels = {"operation": operation, "layer": layer}
        self.collector.increment("memory.operations_total", 1.0, labels)
        self.collector.histogram("memory.duration_ms", duration_ms, labels)

        if not success:
            self.collector.increment("memory.errors_total", 1.0, labels)

    def record_search(
        self,
        query_type: str,
        results_count: int,
        duration_ms: float,
        cached: bool,
    ) -> None:
        """Record a search operation."""
        labels = {"query_type": query_type, "cached": str(cached).lower()}
        self.collector.increment("search.requests_total", 1.0, labels)
        self.collector.histogram("search.results_count", results_count, labels)
        self.collector.histogram("search.duration_ms", duration_ms, labels)

    def record_feedback(
        self,
        feedback_type: str,
        has_correction: bool,
    ) -> None:
        """Record user feedback."""
        labels = {"type": feedback_type, "has_correction": str(has_correction).lower()}
        self.collector.increment("feedback.received_total", 1.0, labels)


class MetricsDashboard:
    """Generate dashboard data from metrics."""

    def __init__(self, collector: MetricsCollector):
        self.collector = collector

    def get_overview(self) -> Dict[str, Any]:
        """Get overview dashboard data."""
        return {
            "inference": self._get_inference_summary(),
            "routing": self._get_routing_summary(),
            "verification": self._get_verification_summary(),
            "memory": self._get_memory_summary(),
            "search": self._get_search_summary(),
            "feedback": self._get_feedback_summary(),
            "system": self._get_system_summary(),
        }

    def _get_inference_summary(self) -> Dict[str, Any]:
        total = self.collector.get_counter("inference.requests_total")
        success = self.collector.get_counter("inference.success_total")
        errors = self.collector.get_counter("inference.errors_total")
        tokens = self.collector.get_counter("inference.tokens_total")

        duration_stats = self.collector.get_histogram_stats("inference.duration_ms")
        tps_stats = self.collector.get_histogram_stats("inference.tokens_per_sec")

        return {
            "total_requests": total,
            "success_rate": success / total if total > 0 else 0,
            "error_rate": errors / total if total > 0 else 0,
            "total_tokens": tokens,
            "avg_duration_ms": duration_stats.get("mean", 0),
            "p95_duration_ms": duration_stats.get("p95", 0),
            "avg_tokens_per_sec": tps_stats.get("mean", 0),
        }

    def _get_routing_summary(self) -> Dict[str, Any]:
        # Get routing changes by reason
        changes = self.collector.get_recent_points("routing.changes_total", limit=100)
        reasons = defaultdict(int)
        for p in changes:
            reasons[p.labels.get("reason", "unknown")] += int(p.value)

        return {
            "total_changes": sum(reasons.values()),
            "by_reason": dict(reasons),
        }

    def _get_verification_summary(self) -> Dict[str, Any]:
        total = self.collector.get_counter("verification.checks_total")
        passed = self.collector.get_counter("verification.passed_total")
        failed = self.collector.get_counter("verification.failed_total")
        corrected = self.collector.get_counter("verification.auto_corrected_total")

        return {
            "total_checks": total,
            "pass_rate": passed / total if total > 0 else 0,
            "fail_rate": failed / total if total > 0 else 0,
            "auto_correction_rate": corrected / failed if failed > 0 else 0,
        }

    def _get_memory_summary(self) -> Dict[str, Any]:
        total = self.collector.get_counter("memory.operations_total")
        errors = self.collector.get_counter("memory.errors_total")
        duration_stats = self.collector.get_histogram_stats("memory.duration_ms")

        return {
            "total_operations": total,
            "error_rate": errors / total if total > 0 else 0,
            "avg_duration_ms": duration_stats.get("mean", 0),
        }

    def _get_search_summary(self) -> Dict[str, Any]:
        total = self.collector.get_counter("search.requests_total")
        duration_stats = self.collector.get_histogram_stats("search.duration_ms")
        results_stats = self.collector.get_histogram_stats("search.results_count")

        return {
            "total_searches": total,
            "avg_duration_ms": duration_stats.get("mean", 0),
            "avg_results": results_stats.get("mean", 0),
        }

    def _get_feedback_summary(self) -> Dict[str, Any]:
        total = self.collector.get_counter("feedback.received_total")
        # Get breakdown by type
        feedback_points = self.collector.get_recent_points("feedback.received_total", limit=500)
        by_type = defaultdict(int)
        corrections = 0
        for p in feedback_points:
            by_type[p.labels.get("type", "unknown")] += int(p.value)
            if p.labels.get("has_correction") == "true":
                corrections += int(p.value)

        return {
            "total_feedback": total,
            "by_type": dict(by_type),
            "corrections_received": corrections,
        }

    def _get_system_summary(self) -> Dict[str, Any]:
        return {
            "cpu_percent": self.collector.get_gauge("system.cpu_percent") or 0,
            "memory_percent": self.collector.get_gauge("system.memory_percent") or 0,
            "gpu_memory_percent": self.collector.get_gauge("gpu.memory_percent") or 0,
            "gpu_utilization_percent": self.collector.get_gauge("gpu.utilization_percent") or 0,
            "process_memory_mb": self.collector.get_gauge("process.memory_mb") or 0,
        }

    def export_json(self, filepath: Path) -> None:
        """Export dashboard data to JSON file."""
        data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "overview": self.get_overview(),
            "raw_metrics": [
                {
                    "name": p.name,
                    "value": p.value,
                    "labels": p.labels,
                    "timestamp": p.timestamp,
                    "type": p.metric_type.value,
                }
                for p in self.collector.get_recent_points(limit=1000)
            ],
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)


class ObservabilityManager:
    """Main observability coordinator."""

    def __init__(self, config: Config):
        self.config = config
        self.collector = MetricsCollector()
        self.performance = PerformanceMonitor(self.collector)
        self.inference = InferenceTracker(self.collector)
        self.dashboard = MetricsDashboard(self.collector)

        if config.observability.enabled:
            self.performance.start(config.observability.metrics_interval_seconds)

    def shutdown(self) -> None:
        """Shutdown observability."""
        self.performance.stop()

    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get summary of all metrics."""
        return self.dashboard.get_overview()

    def export_dashboard(self, filepath: Path) -> None:
        """Export dashboard to file."""
        self.dashboard.export_json(filepath)

    def get_prometheus_metrics(self) -> str:
        """Get metrics in Prometheus format."""
        return self.collector.export_prometheus()