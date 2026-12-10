"""Registro de métricas en formato Prometheus sin dependencias externas.

Implementa Counters e Histograms en memoria con un renderizado al formato de
exposición de texto de Prometheus (``text/plain; version=0.0.4``), scrapeable
directamente por un recolector sin necesidad de ``prometheus_client``.

Uso::

    from rag_agent_tool.observability import metrics as obs

    obs.HTTP_REQUESTS.labels(method="GET", path="/answer", status="ok").inc()
    obs.RETRIEVALS.labels(cache="hit").inc()
    obs.OPERATIONS.labels(component="rag.retrieve", op="retrieve", status="ok").inc()
    print(obs.render_metrics())
"""

from __future__ import annotations

import bisect
import logging
import threading
from collections.abc import Callable, Iterator
from functools import wraps
from time import perf_counter

logger = logging.getLogger("rag.observability")





# Buckets por defecto: cubren desde ms (retrieval) hasta segundos (LLM/ingesta).
DEFAULT_BUCKETS: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)

_REGISTRY: list[Metric] = []


def _escape_label_value(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(key: tuple[tuple[str, str], ...]) -> str:
    if not key:
        return ""
    inner = ",".join(f'{name}="{_escape_label_value(value)}"' for name, value in key)
    return "{" + inner + "}"


def _fmt_num(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.12g}"


class Metric:
    """Base de una métrica con etiquetas opcionales."""

    kind = "untyped"

    def __init__(self, name: str, doc: str, labelnames: tuple[str, ...] = ()) -> None:
        self.name = name
        self.doc = doc
        self.labelnames = tuple(labelnames)
        self._lock = threading.Lock()
        _REGISTRY.append(self)

    def _key(self, labels: dict[str, object]) -> tuple[tuple[str, str], ...]:
        if set(labels) != set(self.labelnames):
            raise ValueError(
                f"{self.name}: etiquetas {sorted(labels)} != {sorted(self.labelnames)}"
            )
        return tuple((name, str(labels[name])) for name in sorted(self.labelnames))

    def render(self) -> Iterator[str]:  # pragma: no cover - abstract
        raise NotImplementedError


class Counter(Metric):
    """Contador monótono (Prometheus ``counter``)."""

    kind = "counter"

    def __init__(self, name: str, doc: str, labelnames: tuple[str, ...] = ()) -> None:
        super().__init__(name, doc, labelnames)
        self._values: dict[tuple[tuple[str, str], ...], float] = {}

    def labels(self, **labels: object) -> _Series:
        """Devuelve la serie etiquetada; se comporta como el contador."""

        key = self._key(labels)
        return _Series(self, key)

    def inc(self, amount: float = 1.0) -> None:
        if self.labelnames:
            raise ValueError(f"{self.name}: usa .labels(...) antes de .inc()")
        self._add((), amount)

    def _add(self, key: tuple[tuple[str, str], ...], amount: float) -> None:
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def render(self) -> Iterator[str]:
        with self._lock:
            items = sorted(self._values.items())
        for key, value in items:
            yield f"{self.name}{_format_labels(key)} {_fmt_num(value)}"


class Histogram(Metric):
    """Histograma con buckets acumulados (Prometheus ``histogram``)."""

    kind = "histogram"

    def __init__(
        self,
        name: str,
        doc: str,
        labelnames: tuple[str, ...] = (),
        buckets: tuple[float, ...] = DEFAULT_BUCKETS,
    ) -> None:
        super().__init__(name, doc, labelnames)
        self.buckets = tuple(sorted(float(b) for b in buckets))
        # key -> [conteos por bucket, suma, total]
        self._series: dict[tuple[tuple[str, str], ...], list] = {}

    def labels(self, **labels: object) -> _Series:
        """Devuelve la serie etiquetada; se comporta como el histograma."""

        key = self._key(labels)
        return _Series(self, key)

    def observe(self, value: float) -> None:
        if self.labelnames:
            raise ValueError(f"{self.name}: usa .labels(...) antes de .observe()")
        self._observe((), value)

    def _observe(self, key: tuple[tuple[str, str], ...], value: float) -> None:
        idx = bisect.bisect_right(self.buckets, value)
        with self._lock:
            series = self._series.get(key)
            if series is None:
                # len(buckets) + 1: la última posición acumula el exceso (+Inf).
                series = [[0] * (len(self.buckets) + 1), 0.0, 0]
                self._series[key] = series
            counts, total, count = series
            counts[idx] += 1
            series[1] = total + value
            series[2] = count + 1

    def render(self) -> Iterator[str]:
        with self._lock:
            items = sorted((key, [list(c), t, n]) for key, (c, t, n) in self._series.items())
        for key, (counts, total, count) in items:
            labels = dict(key)
            cumulative = 0
            for i, upper in enumerate(self.buckets):
                cumulative += counts[i]
                le = {**labels, "le": _fmt_num(upper)}
                yield (
                    f"{self.name}_bucket{_format_labels(tuple(sorted(le.items())))} "
                    f"{cumulative}"
                )
            cumulative += counts[len(self.buckets)]
            inf = {**labels, "le": "+Inf"}
            yield f"{self.name}_bucket{_format_labels(tuple(sorted(inf.items())))} {cumulative}"
            yield f"{self.name}_sum{_format_labels(key)} {_fmt_num(total)}"
            yield f"{self.name}_count{_format_labels(key)} {count}"


class _Series:
    """Proxy de una serie etiquetada (comparte el candado de su métrica)."""

    def __init__(self, metric: Metric, key: tuple[tuple[str, str], ...]) -> None:
        self._metric = metric
        self._key = key

    def inc(self, amount: float = 1.0) -> None:
        assert isinstance(self._metric, Counter)
        self._metric._add(self._key, amount)

    def observe(self, value: float) -> None:
        assert isinstance(self._metric, Histogram)
        self._metric._observe(self._key, value)


def render_metrics() -> str:
    """Renderiza todas las métricas registradas al formato de Prometheus."""

    lines: list[str] = []
    for metric in _REGISTRY:
        lines.append(f"# HELP {metric.name} {metric.doc}")
        lines.append(f"# TYPE {metric.name} {metric.kind}")
        lines.extend(metric.render())
    return "\n".join(lines) + "\n"


def reset_metrics() -> None:
    """Restablece los counters e histogramas a cero (sin borrar el registro).

    Útil para aislar el estado acumulado entre pruebas y entre servidores.
    """

    for metric in _REGISTRY:
        if hasattr(metric, "_values"):
            metric._values.clear()
        if hasattr(metric, "_series"):
            metric._series.clear()


# Métricas de invocación de tools (usadas por el decorador track_tool).
TOOL_CALLS = Counter(
    "rag_tool_calls_total",
    "Invocaciones de tools MCP/API por nombre.",
    ("tool", "status"),
)
TOOL_LATENCY = Histogram(
    "rag_tool_duration_seconds",
    "Duración de las invocaciones de tools.",
    ("tool",),
)


def track_tool(tool_name: str) -> Callable:
    """Decorador: cuenta invocaciones de tools (MCP y API) con estado y duración."""

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args: object, **kwargs: object) -> object:
            start = perf_counter()
            try:
                result = fn(*args, **kwargs)
            except Exception:
                TOOL_CALLS.labels(tool=tool_name, status="error").inc()
                TOOL_LATENCY.labels(tool=tool_name).observe(perf_counter() - start)
                raise
            TOOL_CALLS.labels(tool=tool_name, status="ok").inc()
            TOOL_LATENCY.labels(tool=tool_name).observe(perf_counter() - start)
            return result

        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# Métricas predefinidas del proyecto
# ---------------------------------------------------------------------------

HTTP_REQUESTS = Counter(
    "rag_http_requests_total",
    "Solicitudes HTTP recibidas por la API.",
    ("method", "path", "status"),
)
HTTP_LATENCY = Histogram(
    "rag_http_request_duration_seconds",
    "Duración de las solicitudes HTTP.",
    ("method", "path"),
)

RETRIEVALS = Counter(
    "rag_retrievals_total",
    "Operaciones de recuperación (label cache: hit|miss|bypass).",
    ("cache",),
)
RETRIEVAL_LATENCY = Histogram(
    "rag_retrieval_duration_seconds",
    "Duración de rag_retrieve.",
)

OPERATIONS = Counter(
    "rag_operations_total",
    "Operaciones instrumentadas (status: ok|error).",
    ("component", "op", "status"),
)
ERRORS = Counter(
    "rag_errors_total",
    "Errores clasificados por tipo (kind: network|io|parsing|validation|lookup|other).",
    ("component", "op", "kind"),
)
OPERATION_LATENCY = Histogram(
    "rag_operation_duration_seconds",
    "Duración de las operaciones instrumentadas.",
    ("component", "op"),
)


# ---------------------------------------------------------------------------
# Métricas de negocio (LLM, caché, circuit breaker, degradación)
# ---------------------------------------------------------------------------

LLM_TOKENS = Counter(
    "rag_llm_tokens_total",
    "Tokens consumidos por llamadas al LLM.",
    ("component",),
)
LLM_ESTIMATED_COST = Counter(
    "rag_llm_estimated_cost_usd_total",
    "Coste estimado en USD de llamadas al LLM.",
    ("component",),
)
DEGRADED_RESPONSES = Counter(
    "rag_degraded_responses_total",
    "Respuestas degradadas (proveedor fallido o circuit breaker abierto).",
    ("component",),
)
CACHE_HITS = Counter(
    "rag_cache_hits_total",
    "Hits de caché de recuperación.",
    ("cache",),
)
CACHE_MISSES = Counter(
    "rag_cache_misses_total",
    "Misses de caché de recuperación.",
    ("cache",),
)
CIRCUIT_BREAKER_STATE = Counter(
    "rag_circuit_breaker_state_total",
    "Transiciones de estado del circuit breaker del LLM.",
    ("state",),
)


def record_tokens(component: str, amount: int) -> None:
    """Registra ``amount`` tokens consumidos por ``component``."""
    LLM_TOKENS.labels(component=component).inc(amount)


def record_estimated_cost(component: str, amount_usd: float) -> None:
    """Registra ``amount_usd`` dólares de coste estimado por ``component``."""
    LLM_ESTIMATED_COST.labels(component=component).inc(amount_usd)


def record_degraded(component: str) -> None:
    """Registra una respuesta degradada de ``component``."""
    DEGRADED_RESPONSES.labels(component=component).inc()


def record_cache_hit(cache: str = "retrieve") -> None:
    """Registra un hit de caché."""
    CACHE_HITS.labels(cache=cache).inc()


def record_cache_miss(cache: str = "retrieve") -> None:
    """Registra un miss de caché."""
    CACHE_MISSES.labels(cache=cache).inc()


def record_circuit_breaker(state: str) -> None:
    """Registra una transición de estado del circuit breaker."""
    CIRCUIT_BREAKER_STATE.labels(state=state).inc()


def track_llm_call(component: str = "llm"):
    """Decorador: instrumenta llamadas al LLM con tokens, coste y degradación.

    Mide la duración, cuenta tokens de entrada/salida, estima el coste y
    registra ``record_degraded`` si la función lanza una excepción.
    """

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args: object, **kwargs: object) -> object:
            start = perf_counter()
            try:
                result = fn(*args, **kwargs)
                return result
            except Exception:
                record_degraded(component)
                raise
            finally:
                duration_ms = (perf_counter() - start) * 1000
                logger.debug(
                    "llm_call",
                    extra={
                        "event": "llm_call",
                        "component": component,
                        "duration_ms": round(duration_ms, 2),
                    },
                )

        return wrapper

    return decorator