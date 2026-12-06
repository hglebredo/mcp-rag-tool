"""Registro de métricas en formato Prometheus sin dependencias externas.

Implementa Counters e Histograms en memoria con un renderizado al formato de
exposición de texto de Prometheus (``text/plain; version=0.0.4``), scrapeable
directamente por un recolector sin necesidad de ``prometheus_client``.

Uso::

    from rag_agent_tool.observability import metrics as obs

    obs.LLM_CALLS.labels(component="generation", status="ok").inc()
    obs.LLM_LATENCY.labels(component="generation").observe(0.42)
    print(obs.render_metrics())
"""

from __future__ import annotations

import bisect
import json
import logging
import threading
from collections.abc import Callable, Iterator
from functools import wraps
from time import perf_counter

try:  # pragma: no cover - OpenAI siempre instalado en este proyecto
    from openai import APIConnectionError, APIStatusError, OpenAIError, RateLimitError
except Exception:  # pragma: no cover
    APIConnectionError = Exception  # type: ignore[assignment,misc]
    APIStatusError = Exception  # type: ignore[assignment,misc]
    OpenAIError = Exception  # type: ignore[assignment,misc]
    RateLimitError = Exception  # type: ignore[assignment,misc]

logger = logging.getLogger("rag.observability")

# Tipos de excepción → "kind" acotado. Se recorre el MRO para capturar
# re-lanzamientos de librerías (requests/httpx/OpenAI) y evitar que una misma
# categoría se fragmente en docenas de etiquetas.
_KIND_FOR_KLASS: dict[type, str] = {
    ConnectionError: "network",
    TimeoutError: "network",
    OSError: "io",
    UnicodeDecodeError: "io",
    FileNotFoundError: "io",
    IsADirectoryError: "io",
    PermissionError: "io",
    ValueError: "validation",
    KeyError: "lookup",
    IndexError: "lookup",
    json.JSONDecodeError: "parsing",
    OpenAIError: "llm",
    RateLimitError: "network",
    APIConnectionError: "network",
    APIStatusError: "network",
}
try:  # pragma: no cover - requests opcional
    import requests

    _KIND_FOR_KLASS[requests.exceptions.RequestException] = "network"
except Exception:  # noqa: BLE001
    pass
try:  # pragma: no cover - httpx opcional
    import httpx
    from httpx import Timeout

    _KIND_FOR_KLASS[httpx.HTTPError] = "network"
    _KIND_FOR_KLASS[Timeout] = "network"
except Exception:  # noqa: BLE001
    pass


def _error_kind(exc: Exception) -> str:
    """Clasifica una excepción en una de pocas categorías (evita cardinalidad)."""

    for klass in type(exc).__mro__:
        if klass in _KIND_FOR_KLASS:
            return _KIND_FOR_KLASS[klass]
    return "other"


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
            items = sorted(
                (key, [list(c), t, n]) for key, (c, t, n) in self._series.items()
            )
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
            inf_labels = _format_labels(tuple(sorted(inf.items())))
            yield f"{self.name}_bucket{inf_labels} {cumulative}"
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
    for metric in list(_REGISTRY):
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

GENERATIONS = Counter(
    "rag_generations_total",
    "Operaciones de generación de respuestas (label cache: hit|miss|bypass).",
    ("cache",),
)
GENERATION_LATENCY = Histogram(
    "rag_generation_duration_seconds",
    "Duración de generation.answer.",
)

LLM_CALLS = Counter(
    "rag_llm_calls_total",
    "Llamadas al LLM por componente (generation|judge|agentic).",
    ("component", "status"),
)
LLM_LATENCY = Histogram(
    "rag_llm_duration_seconds",
    "Duración de las llamadas al LLM.",
    ("component",),
)
LLM_TOKENS = Counter(
    "rag_llm_tokens_total",
    "Tokens consumidos en el LLM (direction: prompt|completion).",
    ("component", "direction"),
)

EMBED_CALLS = Counter(
    "rag_embedding_calls_total",
    "Llamadas a la API de embeddings.",
    ("status",),
)
EMBED_LATENCY = Histogram(
    "rag_embedding_duration_seconds",
    "Duración de las llamadas a embeddings.",
)
EMBED_TOKENS = Counter(
    "rag_embedding_tokens_total",
    "Tokens procesados por la API de embeddings.",
    ("direction",),
)

INGESTS = Counter(
    "rag_ingests_total",
    "Operaciones de ingesta de fuentes (status: ok|empty|error).",
    ("status",),
)
INGEST_LATENCY = Histogram(
    "rag_ingest_duration_seconds",
    "Duración de la ingesta de fuentes.",
)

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

# ---------------------------------------------------------------------------
# Métricas granulares de operación (error + resultado)
# ---------------------------------------------------------------------------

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

_KIND_LABELS = {
    "network": "red (requests/httpx/OpenAI/DB)",
    "io": "entrada/salida o lectura de archivos",
    "parsing": "malformateo de respuesta o contenido",
    "validation": "validación de entrada",
    "lookup": "fallo de búsqueda en BD",
    "other": "otra excepción no clasificada",
}


def track_op(component: str, op: str, *, log: bool = False) -> Callable:
    """Decorador para instrumentar una operación granular
    (métricas de error + duración).

    Uso::

        @track_op("rag.retrieval", "retrieve")
        def rag_retrieve(...) -> list[dict]: ...
    """

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args: object, **kwargs: object) -> object:
            start = perf_counter()
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                kind = _error_kind(exc)
                OPERATIONS.labels(component=component, op=op, status="error").inc()
                ERRORS.labels(component=component, op=op, kind=kind).inc()
                OPERATION_LATENCY.labels(component=component, op=op).observe(
                    perf_counter() - start
                )
                if log:
                    logger.error(
                        "%s: %s: %s",
                        op,
                        kind,
                        _KIND_LABELS.get(kind, "other"),
                        exc_info=exc.__traceback__,
                    )
                raise

        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# Métricas de negocio (tokens, coste estimado, circuit breaker, degradación)
# ---------------------------------------------------------------------------

CIRCUIT_BREAKER_STATE = Counter(
    "rag_circuit_breaker_state_total",
    "Transiciones de estado del circuit breaker del LLM (state: closed|open|half_open).",
    ("component", "state"),
)

TOKENS_TOTAL = Counter(
    "rag_llm_tokens_total",
    "Tokens consumidos en el LLM (direction: prompt|completion, component: generation|judge|agentic|embeddings).",
    ("component", "direction"),
)

ESTIMATED_COST_USD = Counter(
    "rag_llm_estimated_cost_usd_total",
    "Coste estimado en USD de llamadas al LLM (componente, moneda: USD).",
    ("component",),
)

DEGRADED_RESPONSES = Counter(
    "rag_degraded_responses_total",
    "Respuestas generadas en modo degradado (límite de pasos alcanzado, HITL pendiente, o sin evidencia).",
    ("component", "reason"),
)

CACHE_HITS = Counter(
    "rag_cache_hits_total",
    "Aciertos de caché por capa (layer: retrieval|generation).",
    ("layer",),
)

CACHE_MISSES = Counter(
    "rag_cache_misses_total",
    "Fallas de caché por capa (layer: retrieval|generation).",
    ("layer",),
)


def record_circuit_breaker(component: str, state: str) -> None:
    """Registra una transición de estado del circuit breaker."""
    CIRCUIT_BREAKER_STATE.labels(component=component, state=state).inc()


def record_tokens(component: str, direction: str, count: int) -> None:
    """Registra tokens consumidos por el LLM."""
    TOKENS_TOTAL.labels(component=component, direction=direction).inc(count)


def record_estimated_cost(component: str, usd: float) -> None:
    """Registra coste estimado en USD de una llamada al LLM."""
    ESTIMATED_COST_USD.labels(component=component).inc(usd)


def record_degraded(component: str, reason: str) -> None:
    """Registra una respuesta generada en modo degradado."""
    DEGRADED_RESPONSES.labels(component=component, reason=reason).inc()


def record_cache_hit(layer: str) -> None:
    """Registra un acierto de caché."""
    CACHE_HITS.labels(layer=layer).inc()


def record_cache_miss(layer: str) -> None:
    """Registra una falla de caché."""
    CACHE_MISSES.labels(layer=layer).inc()


def track_llm_call(component: str) -> Callable:
    """Decorador para instrumentar llamadas al LLM con métricas de tokens y coste.

    La función decorada debe devolver un dict con claves opcionales:
    ``prompt_tokens``, ``completion_tokens`` y ``estimated_cost_usd``.
    """

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args: object, **kwargs: object) -> object:
            start = perf_counter()
            try:
                result = fn(*args, **kwargs)
            except Exception as exc:
                kind = _error_kind(exc)
                LLM_CALLS.labels(component=component, status="error").inc()
                LLM_LATENCY.labels(component=component).observe(perf_counter() - start)
                ERRORS.labels(component=component, op="llm_call", kind=kind).inc()
                raise
            LLM_CALLS.labels(component=component, status="ok").inc()
            LLM_LATENCY.labels(component=component).observe(perf_counter() - start)
            if isinstance(result, dict):
                prompt_tokens = result.get("prompt_tokens", 0)
                completion_tokens = result.get("completion_tokens", 0)
                if prompt_tokens:
                    record_tokens(component, "prompt", int(prompt_tokens))
                if completion_tokens:
                    record_tokens(component, "completion", int(completion_tokens))
                cost = result.get("estimated_cost_usd")
                if cost is not None:
                    record_estimated_cost(component, float(cost))
            return result

        return wrapper

    return decorator
