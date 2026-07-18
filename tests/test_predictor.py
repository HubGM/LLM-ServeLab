from __future__ import annotations

import asyncio
import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from servelab.predictor.analytical import (
    AnalyticalLatencyPredictor,
    AnalyticalModel,
)
from servelab.predictor.calibration import (
    ResidualCalibrator,
    brier_score,
    classification_metrics,
    expected_calibration_error,
    reliability_buckets,
)
from servelab.predictor.features import RequestFeatureBuilder, WorkerFeatureStore
from servelab.predictor.metrics import PredictionMetrics
from servelab.predictor.online_linear import (
    FEATURE_NAMES,
    TARGET_FEATURE_NAMES,
    OnlineLinearPredictor,
    chronological_split,
    feature_vector,
    fit_online_model,
)
from servelab.predictor.persistence import (
    PredictorModelStore,
    model_from_payload,
    model_to_payload,
)
from servelab.predictor.registry import PredictorRegistry
from servelab.predictor.security import assert_safe_persistence
from servelab.predictor.shadow import (
    AsyncPredictionDiagnosticRecorder,
    PredictionTicket,
    ShadowPredictorRuntime,
)
from servelab.predictor.types import (
    FEATURE_SCHEMA_VERSION,
    CompletedPredictionSample,
    PredictionResult,
    RequestFeatures,
    WorkerFeatures,
)
from servelab.server.app import _SSEContentProbe, _predict_shadow_latency
from servelab.utils.config import config_from_dict
from servelab.workers.state import (
    CircuitState,
    HealthStatus,
    WorkerState,
)


def request_features(
    *,
    input_tokens: int = 128,
    output_tokens: int = 32,
    matched_tokens: int = 0,
    now: float = 10.0,
) -> RequestFeatures:
    return RequestFeatureBuilder().build(
        input_tokens=input_tokens,
        requested_output_tokens=output_tokens,
        stream=True,
        exact_matched_prefix_tokens=matched_tokens,
        workload_class="mixed",
        prefix_features_healthy=matched_tokens > 0,
        now=now,
    )


def worker_features(
    worker_id: str = "worker-a",
    *,
    active: int = 0,
    age_ms: float = 0.0,
    e2e_ms: float | None = 900.0,
) -> WorkerFeatures:
    return WorkerFeatures(
        worker_id=worker_id,
        active_requests=active,
        average_active_requests_recent=float(active),
        waiting_requests=0,
        recent_completed_rps=8.0,
        recent_prefill_tokens_per_second=1_200.0,
        recent_decode_tokens_per_second=40.0,
        recent_ttft_ewma_ms=100.0,
        recent_tpot_ewma_ms=25.0,
        recent_e2e_ewma_ms=e2e_ms,
        recent_error_rate=0.0,
        recent_timeout_rate=0.0,
        circuit_state="CLOSED",
        event_source_health="HEALTHY",
        exact_prefix_confidence=1.0,
        gpu_utilization_ratio=0.5,
        gpu_memory_utilization_ratio=0.7,
        feature_timestamp_monotonic=10.0,
        feature_age_ms=age_ms,
    )


def analytical_model() -> AnalyticalModel:
    return AnalyticalModel(
        intercept_ms=10.0,
        prefill_ms_per_token=0.5,
        default_decode_ms_per_token=20.0,
        fixed_gateway_overhead_ms=2.0,
        calibration_min_uncached_tokens=1,
        calibration_max_uncached_tokens=2048,
        model_version="test-model-v1",
    )


def analytical_predictor(
    model: AnalyticalModel | None = None,
) -> AnalyticalLatencyPredictor:
    return AnalyticalLatencyPredictor(
        analytical_model() if model is None else model,
        slo_ttft_ms=750.0,
        slo_e2e_ms=2_500.0,
        feature_stale_after_ms=1_000.0,
    )


def completed_sample(index: int) -> CompletedPredictionSample:
    request = request_features(
        input_tokens=64 + index * 4,
        output_tokens=16 + index % 8,
        now=float(index),
    )
    worker = worker_features(active=index % 4, e2e_ms=500.0 + index)
    analytical_ttft = 80.0 + index * 0.5
    analytical_e2e = analytical_ttft + 300.0 + index
    actual_ttft = 25.0 + 0.8 * request.input_tokens + 20.0 * worker.active_requests
    actual_e2e = actual_ttft + 13.0 * request.requested_output_tokens
    return CompletedPredictionSample(
        completion_timestamp_monotonic=float(index + 1),
        request=request,
        worker=worker,
        analytical_ttft_ms=analytical_ttft,
        analytical_e2e_ms=analytical_e2e,
        actual_ttft_ms=actual_ttft,
        actual_e2e_ms=actual_e2e,
        predicted_ttft_ms=analytical_ttft,
        predicted_e2e_ms=analytical_e2e,
    )


def test_request_features_build_from_existing_headers_once() -> None:
    builder = RequestFeatureBuilder()
    features = builder.from_headers(
        {
            "x-servelab-input-tokens": "128",
            "x-servelab-expected-output-tokens": "32",
            "x-servelab-workload-class": "mixed",
        },
        {"max_tokens": 64, "stream": True},
        exact_matched_prefix_tokens=48,
        prefix_features_healthy=True,
        now=5.0,
    )
    assert features.input_tokens == 128
    assert features.requested_output_tokens == 32
    assert features.uncached_input_tokens == 80
    assert features.safe_request_class == "i128_o32_s"
    assert builder.build_count == 1


def test_missing_trusted_request_context_is_explicit() -> None:
    features = RequestFeatureBuilder().from_headers(
        {}, {"max_tokens": 16, "stream": True}, now=1.0
    )
    assert features.request_context_available is False
    assert features.input_tokens == 0
    assert features.prefix_features_healthy is False


def test_worker_feature_snapshot_is_immutable() -> None:
    snapshot = worker_features()
    with pytest.raises(FrozenInstanceError):
        snapshot.active_requests = 9  # type: ignore[misc]


def test_stale_worker_feature_lowers_analytical_confidence() -> None:
    result = analytical_predictor().predict(
        request_features(), worker_features(age_ms=2_000.0)
    )
    assert result.prediction_confidence == "LOW"
    assert result.fallback_reason == "worker_features_stale"


def test_predictor_feature_builder_has_no_tokenizer_dependency() -> None:
    builder = RequestFeatureBuilder()
    assert not hasattr(builder, "tokenizer")
    builder.build(
        input_tokens=8,
        requested_output_tokens=4,
        stream=True,
        now=1.0,
    )
    assert builder.build_count == 1


def test_analytical_prefill_uses_milliseconds_per_uncached_token() -> None:
    predictor = analytical_predictor()
    breakdown = predictor.breakdown(
        request_features(input_tokens=100, matched_tokens=40),
        worker_features(e2e_ms=None),
    )
    assert breakdown.prefill_ms == pytest.approx(40.0)


def test_analytical_decode_uses_tokens_per_second() -> None:
    predictor = analytical_predictor()
    breakdown = predictor.breakdown(
        request_features(output_tokens=20), worker_features(e2e_ms=None)
    )
    assert breakdown.decode_ms == pytest.approx(500.0)


def test_analytical_queue_estimate_has_time_units() -> None:
    predictor = analytical_predictor()
    breakdown = predictor.breakdown(
        request_features(),
        replace(
            worker_features(active=2, e2e_ms=600.0),
            waiting_requests=2,
        ),
    )
    assert breakdown.queue_ms == pytest.approx(424.0)


def test_missing_cost_model_falls_back_to_worker_ewma() -> None:
    predictor = AnalyticalLatencyPredictor(
        None, slo_ttft_ms=750, slo_e2e_ms=2_500
    )
    result = predictor.predict(request_features(), worker_features())
    assert result.predicted_ttft_ms == 100.0
    assert result.predicted_e2e_ms == 900.0
    assert result.fallback_reason == "cost_model_unavailable"


def test_out_of_calibration_range_lowers_confidence() -> None:
    result = analytical_predictor().predict(
        request_features(input_tokens=4096), worker_features()
    )
    assert result.prediction_confidence == "LOW"
    assert result.fallback_reason == "uncached_tokens_out_of_range"


def test_online_model_cold_start_falls_back_analytical() -> None:
    online = OnlineLinearPredictor(
        min_samples=2,
        window_size=4,
        slo_ttft_ms=750,
        slo_e2e_ms=2_500,
    )
    analytical = analytical_predictor().predict(
        request_features(), worker_features()
    )
    result = online.predict(request_features(), worker_features(), analytical)
    assert result.fallback_reason == "online_cold_start"
    assert result.predicted_e2e_ms == analytical.predicted_e2e_ms


def test_online_ridge_fit_predicts_ttft_and_e2e() -> None:
    samples = tuple(completed_sample(index) for index in range(80))
    model = fit_online_model(samples, mode="direct", l2_regularization=0.001)
    sample = samples[-1]
    analytical = PredictionResult(
        worker_id=sample.worker.worker_id,
        predicted_ttft_ms=sample.analytical_ttft_ms,
        predicted_e2e_ms=sample.analytical_e2e_ms,
        predicted_slo_probability=0.5,
        prediction_confidence="MEDIUM",
        predictor_type="analytical",
        predictor_version="test",
        feature_version=FEATURE_SCHEMA_VERSION,
        fallback_reason=None,
        decision_cost_us=0,
    )
    ttft, e2e = model.predict(feature_vector(sample.request, sample.worker, analytical))
    assert abs(ttft - sample.actual_ttft_ms) < 5.0
    assert abs(e2e - sample.actual_e2e_ms) < 5.0


def test_online_sample_window_is_bounded() -> None:
    online = OnlineLinearPredictor(
        min_samples=2,
        window_size=3,
        slo_ttft_ms=750,
        slo_e2e_ms=2_500,
    )
    for index in range(5):
        online.add_sample(completed_sample(index))
    assert online.sample_count == 3


def test_chronological_split_preserves_order() -> None:
    train, validation, holdout = chronological_split(tuple(range(10)))
    assert train == tuple(range(6))
    assert validation == (6, 7)
    assert holdout == (8, 9)


def test_online_features_exclude_targets_and_completion_time() -> None:
    assert TARGET_FEATURE_NAMES.isdisjoint(FEATURE_NAMES)
    assert all("actual_" not in name for name in FEATURE_NAMES)
    assert "completion_timestamp_monotonic" not in FEATURE_NAMES


def test_online_model_swap_replaces_reference_atomically() -> None:
    online = OnlineLinearPredictor(
        min_samples=2,
        window_size=100,
        slo_ttft_ms=750,
        slo_e2e_ms=2_500,
    )
    first = fit_online_model(
        tuple(completed_sample(index) for index in range(20)),
        mode="residual",
        l2_regularization=1.0,
    )
    second = replace(first, model_version="replacement")
    online.install_model(first)
    online.install_model(second)
    assert online.model is second


def test_invalid_model_schema_falls_back_on_load(tmp_path: Path) -> None:
    store = PredictorModelStore(tmp_path / "model.json")
    payload = model_to_payload(
        fit_online_model(
            tuple(completed_sample(index) for index in range(20)),
            mode="residual",
            l2_regularization=1.0,
        )
    )
    payload["schema_version"] = "future"
    payload["checksum"] = "not-valid-after-edit"
    store.path.write_text(json.dumps(payload), encoding="utf-8")
    assert store.load() is None
    assert store.last_load_error == "invalid_model"


def test_model_checksum_failure_is_rejected() -> None:
    payload = model_to_payload(
        fit_online_model(
            tuple(completed_sample(index) for index in range(20)),
            mode="residual",
            l2_regularization=1.0,
        )
    )
    payload["sample_count"] += 1
    with pytest.raises(ValueError, match="checksum"):
        model_from_payload(payload)


def test_model_store_atomic_round_trip(tmp_path: Path) -> None:
    model = fit_online_model(
        tuple(completed_sample(index) for index in range(20)),
        mode="residual",
        l2_regularization=1.0,
    )
    store = PredictorModelStore(tmp_path / "models" / "latest.json")
    store.save(model)
    assert store.load() == model
    assert not list(store.path.parent.glob("*.tmp"))


def test_residual_uncertainty_uses_completed_residuals() -> None:
    calibrator = ResidualCalibrator()
    calibrator.add(
        predicted_ttft_ms=100,
        actual_ttft_ms=110,
        predicted_e2e_ms=500,
        actual_e2e_ms=530,
    )
    assert calibrator.uncertainty_ms("ttft") == 10
    assert calibrator.uncertainty_ms("e2e") == 30


def test_slo_probability_is_bounded_and_margin_sensitive() -> None:
    calibrator = ResidualCalibrator()
    likely = calibrator.probability(
        predicted_ttft_ms=100,
        predicted_e2e_ms=500,
        slo_ttft_ms=750,
        slo_e2e_ms=2_500,
    )
    unlikely = calibrator.probability(
        predicted_ttft_ms=1_000,
        predicted_e2e_ms=3_000,
        slo_ttft_ms=750,
        slo_e2e_ms=2_500,
    )
    assert 0 <= unlikely < likely <= 1


def test_brier_score() -> None:
    assert brier_score([0.9, 0.1], [True, False]) == pytest.approx(0.01)


def test_reliability_buckets_and_calibration_error() -> None:
    buckets = reliability_buckets([0.1, 0.9], [False, True], bucket_count=2)
    assert [bucket.count for bucket in buckets] == [1, 1]
    assert expected_calibration_error(
        [0.1, 0.9], [False, True], bucket_count=2
    ) == pytest.approx(0.1)


def test_slo_classification_precision_recall_and_f1() -> None:
    metrics = classification_metrics(
        [0.9, 0.8, 0.2, 0.1], [True, False, True, False]
    )
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.f1 == 0.5
    assert metrics.false_accept_rate == 0.5
    assert metrics.false_reject_rate == 0.5


def test_shadow_prediction_does_not_change_actual_worker_or_state() -> None:
    first = worker_features("worker-a", active=0, e2e_ms=2_000)
    second = worker_features("worker-b", active=0, e2e_ms=100)
    registry = PredictorRegistry(analytical_predictor(), mode="analytical")
    shadow = registry.predict_candidates(
        request_features(),
        (first, second),
        actual_worker_id="worker-a",
    )
    assert shadow.actual_worker_id == "worker-a"
    assert first.active_requests == 0
    assert second.active_requests == 0


def test_unselected_worker_never_receives_completion_label() -> None:
    class FeatureStore:
        def record_completion(self, *args: object, **kwargs: object) -> None:
            pass

    online = OnlineLinearPredictor(
        min_samples=2,
        window_size=4,
        slo_ttft_ms=750,
        slo_e2e_ms=2_500,
    )
    analytical = analytical_predictor()
    shadow = PredictorRegistry(
        analytical, online, mode="hybrid"
    ).predict_candidates(
        request_features(),
        (worker_features("worker-a"), worker_features("worker-b")),
        actual_worker_id="worker-a",
    )
    runtime = ShadowPredictorRuntime(
        registry=PredictorRegistry(analytical, online, mode="hybrid"),
        feature_store=FeatureStore(),  # type: ignore[arg-type]
        analytical=analytical,
        online=online,
    )
    runtime.observe_completion(
        PredictionTicket(shadow),
        selected_worker_id="worker-b",
        actual_ttft_ms=100,
        actual_e2e_ms=500,
        output_tokens=16,
        succeeded=True,
    )
    assert online.sample_count == 0


def test_predictor_exception_returns_none_to_routing_boundary() -> None:
    class Exploding:
        def predict(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("boom")

    fleet = SimpleNamespace(predictor=Exploding())
    state = WorkerState(
        worker_id="worker-a",
        backend="sglang",
        model="model",
        base_url="http://worker",
        gpu_id=0,
    )
    assert (
        _predict_shadow_latency(
            fleet,  # type: ignore[arg-type]
            request_features(),
            (state,),
            actual_worker_id="worker-a",
        )
        is None
    )


def test_bounded_diagnostics_drops_when_full() -> None:
    recorder = AsyncPredictionDiagnosticRecorder(
        output_path=None, sample_rate=1.0, queue_capacity=1
    )
    recorder.enqueue_nowait({"record_type": "prediction"})
    recorder.enqueue_nowait({"record_type": "prediction"})
    assert recorder.enqueued == 1
    assert recorder.dropped == 1


def test_prediction_metrics_have_only_bounded_label_names() -> None:
    labels = {
        label
        for metric_labels in PredictionMetrics.label_names.values()
        for label in metric_labels
    }
    assert labels.isdisjoint(
        {"request_id", "session_id", "worker_url", "model_path", "feature_value"}
    )


def test_persistence_rejects_prompt_token_ids_hash_and_salt() -> None:
    for key in ("prompt", "token_ids", "block_hash", "tenant_salt"):
        with pytest.raises(ValueError, match="forbidden"):
            assert_safe_persistence({key: "sensitive"})


def test_persisted_model_contains_coefficients_not_request_content() -> None:
    payload = model_to_payload(
        fit_online_model(
            tuple(completed_sample(index) for index in range(20)),
            mode="residual",
            l2_regularization=1.0,
        )
    )
    encoded = json.dumps(payload)
    assert "coefficients" in encoded
    assert all(
        forbidden not in payload
        for forbidden in ("prompt", "token_ids", "tenant_salt", "block_hash")
    )


def test_sse_probe_finds_first_nonempty_content_across_chunks() -> None:
    probe = _SSEContentProbe()
    assert not probe.feed(
        b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
    )
    assert not probe.feed(b'data: {"choices":[{"delta":{"content":')
    assert probe.feed(b'"hello"}}]}\n\n')


def test_predictor_config_defaults_disabled_and_shadow_only() -> None:
    config = config_from_dict({})
    assert config.predictor.enabled is False
    assert config.predictor.routing_mode == "shadow"
    with pytest.raises(ValueError, match="remain shadow"):
        config_from_dict({"predictor": {"routing_mode": "active"}})


def test_worker_feature_store_publishes_new_immutable_directory() -> None:
    class Registry:
        async def snapshots(self) -> tuple[WorkerState, ...]:
            state = WorkerState(
                worker_id="worker-a",
                backend="sglang",
                model="model",
                base_url="http://worker",
                gpu_id=0,
                health_status=HealthStatus.HEALTHY,
                readiness_status=HealthStatus.HEALTHY,
                circuit_state=CircuitState.CLOSED,
            )
            return (state,)

    async def scenario() -> None:
        store = WorkerFeatureStore(
            Registry(),  # type: ignore[arg-type]
            gpu_provider=None,
        )
        before = store.snapshot
        await store.refresh_once()
        after = store.snapshot
        assert before is not after
        assert tuple(after) == ("worker-a",)
        with pytest.raises(TypeError):
            after["worker-b"] = worker_features("worker-b")  # type: ignore[index]

    asyncio.run(scenario())


def test_online_fit_runs_off_event_loop_thread() -> None:
    async def scenario() -> None:
        online = OnlineLinearPredictor(
            min_samples=4,
            window_size=16,
            slo_ttft_ms=750,
            slo_e2e_ms=2_500,
        )
        for index in range(8):
            online.add_sample(completed_sample(index))
        ticker_ran = False

        async def ticker() -> None:
            nonlocal ticker_ran
            await asyncio.sleep(0)
            ticker_ran = True

        await asyncio.gather(online.fit_now(), ticker())
        assert ticker_ran
        assert online.model is not None

    asyncio.run(scenario())
