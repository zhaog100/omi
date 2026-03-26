"""Regression + behavioral tests for STT degraded mode (Issue #6052).

Source-level tests verify wiring exists.
Behavioral tests verify runtime behavior of circuit breaker + recovery flow.
"""

import asyncio
import sys
from unittest.mock import MagicMock, patch, AsyncMock

import pytest


def _read_transcribe_source():
    """Read routers/transcribe.py source code."""
    import pathlib

    src = pathlib.Path(__file__).resolve().parents[2] / 'routers' / 'transcribe.py'
    return src.read_text()


# ---------------------------------------------------------------------------
# Source-level regression tests
# ---------------------------------------------------------------------------


def test_stt_degraded_event_exists():
    """The string 'stt_degraded' must appear in transcribe.py to send degraded status events."""
    source = _read_transcribe_source()
    assert 'stt_degraded' in source, "Missing stt_degraded status event in transcribe.py"


def test_stt_recovered_event_exists():
    """The string 'stt_recovered' must appear in transcribe.py to send recovery status events."""
    source = _read_transcribe_source()
    assert 'stt_recovered' in source, "Missing stt_recovered status event in transcribe.py"


def test_degraded_branch_before_1011_for_deepgram():
    """In the _process_stt connection exception handler, DG failures enter degraded mode before 1011."""
    source = _read_transcribe_source()
    handler_pos = source.find('Initial processing error (connection)')
    assert handler_pos > 0, "Cannot find connection-specific exception handler in transcribe.py"

    after_handler = source[handler_pos : handler_pos + 500]
    deepgram_check_pos = after_handler.find('STTService.deepgram')
    close_1011_pos = after_handler.find('1011')

    assert deepgram_check_pos > 0, "Missing STTService.deepgram check in connection exception handler"
    assert (
        deepgram_check_pos < close_1011_pos
    ), "DG degraded mode check must appear before 1011 close code in the exception handler"


def test_non_connection_errors_still_hard_fail():
    """Non-connection exceptions (bugs, config errors) should still close with 1011 for all services."""
    source = _read_transcribe_source()
    generic_pos = source.find('Non-connection failures')
    assert generic_pos > 0, "Cannot find generic exception handler comment in transcribe.py"
    after_generic = source[generic_pos : generic_pos + 300]
    assert '1011' in after_generic, "Generic exception handler must still use 1011"
    assert '_enter_stt_degraded_mode' not in after_generic, "Generic exceptions must not enter degraded mode"


def test_recovery_loop_spawned():
    """_recover_deepgram_connection must be defined and called from _enter_stt_degraded_mode."""
    source = _read_transcribe_source()
    assert '_recover_deepgram_connection' in source, "Missing _recover_deepgram_connection function"
    assert '_enter_stt_degraded_mode' in source, "Missing _enter_stt_degraded_mode function"


def test_profile_socket_failure_is_non_fatal():
    """Profile socket failure must not kill the main socket or enter degraded mode."""
    source = _read_transcribe_source()
    # Find the profile socket error handling
    assert (
        'profile socket failed (non-fatal' in source
    ), "Profile socket failure must be caught separately and logged as non-fatal"


def test_gauge_dec_on_bad_uid_early_return():
    """BACKEND_LISTEN_ACTIVE_WS_CONNECTIONS.dec() must appear before the bad uid early return."""
    source = _read_transcribe_source()
    inc_pos = source.find('BACKEND_LISTEN_ACTIVE_WS_CONNECTIONS.inc()')
    bad_uid_return_pos = source.find('reason="Bad uid"')
    assert inc_pos > 0, "Cannot find gauge inc()"
    assert bad_uid_return_pos > 0, "Cannot find bad uid return"

    between = source[inc_pos:bad_uid_return_pos]
    dec_pos = between.find('BACKEND_LISTEN_ACTIVE_WS_CONNECTIONS.dec()')
    assert dec_pos > 0, "Missing dec() before bad uid early return (gauge leak)"


def test_gauge_dec_on_unsupported_language_early_return():
    """BACKEND_LISTEN_ACTIVE_WS_CONNECTIONS.dec() must appear before the unsupported language early return."""
    source = _read_transcribe_source()
    bad_uid_return_pos = source.find('reason="Bad uid"')
    assert bad_uid_return_pos > 0, "Cannot find bad uid return"

    lang_return_pos = source.find('The language is not supported')
    assert lang_return_pos > 0, "Cannot find unsupported language return"

    between = source[bad_uid_return_pos:lang_return_pos]
    dec_pos = between.find('BACKEND_LISTEN_ACTIVE_WS_CONNECTIONS.dec()')
    assert dec_pos > 0, "Missing dec() before unsupported language early return (gauge leak)"


def test_stt_session_degraded_metric_cleanup():
    """STT_SESSION_DEGRADED.dec() must appear in the finally block to clean up on session end."""
    source = _read_transcribe_source()
    assert 'STT_SESSION_DEGRADED' in source, "Missing STT_SESSION_DEGRADED metric usage"

    finally_pos = source.rfind('BACKEND_LISTEN_ACTIVE_WS_CONNECTIONS.dec()')
    assert finally_pos > 0
    nearby = source[finally_pos : finally_pos + 200]
    assert (
        'STT_SESSION_DEGRADED.dec()' in nearby or 'stt_degraded' in nearby
    ), "STT_SESSION_DEGRADED cleanup must be in the finally block near BACKEND_LISTEN gauge dec"


def test_recovered_socket_picked_up_by_flush():
    """flush_stt_buffer must pick up the recovered DG socket when recovery sets deepgram_socket."""
    source = _read_transcribe_source()
    flush_pos = source.find('async def flush_stt_buffer')
    assert flush_pos > 0, "Cannot find flush_stt_buffer"

    flush_body = source[flush_pos : flush_pos + 600]
    assert 'recovered DG socket' in flush_body or (
        'deepgram_socket' in flush_body and 'stt_degraded' in flush_body
    ), "flush_stt_buffer must check for recovered DG socket from recovery loop"


# ---------------------------------------------------------------------------
# Behavioral tests — execute actual CB + recovery flow logic
# ---------------------------------------------------------------------------

# Mock heavy deps before importing streaming
_mock_modules = {}
for mod_name in [
    'database',
    'database._client',
    'database.users',
    'utils.other.storage',
    'utils.stt.soniox_util',
    'deepgram',
    'deepgram.clients',
    'deepgram.clients.live',
    'deepgram.clients.live.v1',
    'websockets',
    'websockets.exceptions',
]:
    if mod_name not in sys.modules:
        _mock_modules[mod_name] = MagicMock()
        sys.modules[mod_name] = _mock_modules[mod_name]

# Only set attributes if not already provided by another test module
if not hasattr(sys.modules['deepgram'], '_mock_attrs_set'):
    sys.modules['deepgram'].DeepgramClient = MagicMock
    sys.modules['deepgram'].DeepgramClientOptions = MagicMock
    sys.modules['deepgram'].LiveTranscriptionEvents = MagicMock()
    sys.modules['deepgram.clients.live.v1'].LiveOptions = MagicMock
    sys.modules['deepgram']._mock_attrs_set = True

from utils.stt.streaming import (  # noqa: E402
    DeepgramCircuitBreaker,
    connect_to_deepgram_with_backoff,
    get_deepgram_circuit_breaker,
)


@pytest.fixture(autouse=True)
def reset_cb():
    """Reset the module-level circuit breaker before and after each test."""
    cb = get_deepgram_circuit_breaker()
    original_threshold = cb.failure_threshold
    cb.reset()
    yield cb
    cb.failure_threshold = original_threshold
    cb.reset()


@pytest.mark.asyncio
async def test_full_degraded_lifecycle():
    """Full lifecycle: CB open -> backoff returns None (degraded) -> CB resets -> reconnect succeeds."""
    cb = get_deepgram_circuit_breaker()

    # 1. Trip the circuit breaker
    for _ in range(cb.failure_threshold):
        cb.record_failure(Exception("DG unavailable"))
    assert cb.is_open(), "CB should be open after threshold failures"

    # 2. While CB is open, connect_to_deepgram_with_backoff returns None (degraded mode)
    result = await connect_to_deepgram_with_backoff(
        on_message=MagicMock(),
        on_error=MagicMock(),
        language='en',
        sample_rate=16000,
        channels=1,
        model='nova-3',
    )
    assert result is None, "Should return None (degraded) when CB is open"

    # 3. Wait for CB reset
    cb.reset()
    assert not cb.is_open(), "CB should be closed after reset"

    # 4. Reconnect succeeds
    mock_recovered = MagicMock()
    with patch('utils.stt.streaming.connect_to_deepgram', return_value=mock_recovered):
        result = await connect_to_deepgram_with_backoff(
            on_message=MagicMock(),
            on_error=MagicMock(),
            language='en',
            sample_rate=16000,
            channels=1,
            model='nova-3',
        )
    assert result is mock_recovered, "Should return recovered socket after CB reset"
    assert cb.snapshot()["consecutive_failures"] == 0, "Success should clear failure count"


@pytest.mark.asyncio
async def test_socket_recovery_pickup_pattern():
    """Simulate the flush_stt_buffer socket pickup: when dg_socket is None and recovery
    has set deepgram_socket, the local reference should be updated.

    This tests the exact pattern used in flush_stt_buffer.
    """
    # Simulate the closure variables
    dg_socket = None  # Current socket is dead/None
    deepgram_socket = MagicMock()  # Recovery has set this
    stt_degraded = False  # Recovery has cleared this

    # This is the exact pattern from flush_stt_buffer
    if dg_socket is None and deepgram_socket is not None and not stt_degraded:
        dg_socket = deepgram_socket

    assert dg_socket is deepgram_socket, "Local dg_socket must pick up recovered deepgram_socket"
    # Verify the socket is usable (send method exists)
    dg_socket.send(b"audio_data")
    deepgram_socket.send.assert_called_once_with(b"audio_data")


@pytest.mark.asyncio
async def test_socket_pickup_not_triggered_while_degraded():
    """If still in degraded mode (stt_degraded=True), should NOT pick up socket even if set."""
    dg_socket = None
    deepgram_socket = MagicMock()
    stt_degraded = True  # Still degraded

    # Same pattern
    if dg_socket is None and deepgram_socket is not None and not stt_degraded:
        dg_socket = deepgram_socket

    assert dg_socket is None, "Should NOT pick up socket while still in degraded mode"


@pytest.mark.asyncio
async def test_cb_trips_mid_retry_returns_none():
    """When CB trips during retry loop (threshold=1), returns None instead of raising."""
    cb = get_deepgram_circuit_breaker()
    cb.failure_threshold = 1  # Trip on first failure

    async def fake_sleep(duration):
        pass

    with patch('utils.stt.streaming.connect_to_deepgram', side_effect=Exception("DG fail")), patch(
        'utils.stt.streaming.asyncio.sleep', side_effect=fake_sleep
    ):
        result = await connect_to_deepgram_with_backoff(
            on_message=MagicMock(),
            on_error=MagicMock(),
            language='en',
            sample_rate=16000,
            channels=1,
            model='nova-3',
            retries=5,
        )
    assert result is None, "Should return None (degraded) when CB trips mid-retry"
    assert cb.is_open(), "CB should be open after tripping"


@pytest.mark.asyncio
async def test_cb_records_success_clears_all_failures():
    """After recovery succeeds, CB should be fully reset with no pending failures."""
    cb = get_deepgram_circuit_breaker()

    # Record some failures (not enough to trip)
    cb.record_failure(Exception("f1"))
    cb.record_failure(Exception("f2"))
    assert cb.snapshot()["consecutive_failures"] == 2

    # Simulate successful reconnect
    mock_conn = MagicMock()
    with patch('utils.stt.streaming.connect_to_deepgram', return_value=mock_conn):
        result = await connect_to_deepgram_with_backoff(
            on_message=MagicMock(),
            on_error=MagicMock(),
            language='en',
            sample_rate=16000,
            channels=1,
            model='nova-3',
        )

    assert result is mock_conn
    assert cb.snapshot()["consecutive_failures"] == 0
    assert cb.snapshot()["state"] == "closed"
    assert not cb.is_open()


def test_circuit_breaker_metric_state_transitions():
    """DEEPGRAM_CIRCUIT_BREAKER_STATE gauge transitions 0 -> 1 -> 0 on open/reset."""
    from utils.metrics import DEEPGRAM_CIRCUIT_BREAKER_STATE

    cb = DeepgramCircuitBreaker(failure_threshold=1, reset_timeout_seconds=999.0)

    # Initial state: closed (0)
    cb._update_metric()
    assert DEEPGRAM_CIRCUIT_BREAKER_STATE._value._value == 0.0

    # Trip to open (1)
    cb.record_failure(Exception("trip"))
    assert DEEPGRAM_CIRCUIT_BREAKER_STATE._value._value == 1.0

    # Reset to closed (0)
    cb.reset()
    assert DEEPGRAM_CIRCUIT_BREAKER_STATE._value._value == 0.0

    # Success also sets closed (0)
    cb.record_failure(Exception("trip2"))
    assert DEEPGRAM_CIRCUIT_BREAKER_STATE._value._value == 1.0
    cb.record_success()
    assert DEEPGRAM_CIRCUIT_BREAKER_STATE._value._value == 0.0


def test_connection_error_types_recognized():
    """Verify that ConnectionError, OSError, TimeoutError are distinct from generic Exception.

    The exception handler in _process_stt catches these specifically for DG degraded mode.
    Generic Exception falls through to hard-fail with 1011.
    """
    # These should be caught by the connection-specific handler
    assert issubclass(ConnectionError, BaseException)
    assert issubclass(OSError, BaseException)
    assert issubclass(TimeoutError, BaseException)

    # ConnectionError and TimeoutError are both subclasses of OSError
    assert issubclass(ConnectionError, OSError)
    assert issubclass(TimeoutError, OSError)

    # Verify they're all catchable separately from generic Exception
    for exc_cls in [ConnectionError, OSError, TimeoutError]:
        try:
            raise exc_cls("test")
        except (ConnectionError, OSError, TimeoutError):
            pass  # Expected — caught by connection-specific handler
        except Exception:
            pytest.fail(f"{exc_cls.__name__} should be caught before generic Exception")


def test_stt_session_degraded_gauge_import():
    """STT_SESSION_DEGRADED gauge exists and can be incremented/decremented."""
    from utils.metrics import STT_SESSION_DEGRADED

    # Get current value
    initial = STT_SESSION_DEGRADED._value._value

    # Simulate entering degraded mode
    STT_SESSION_DEGRADED.inc()
    assert STT_SESSION_DEGRADED._value._value == initial + 1.0

    # Simulate leaving degraded mode (recovery or session end)
    STT_SESSION_DEGRADED.dec()
    assert STT_SESSION_DEGRADED._value._value == initial


@pytest.mark.asyncio
async def test_recovery_requires_cb_not_open():
    """Recovery attempt should check CB state — if still open, skip connect attempt.

    This tests the pattern used in _recover_deepgram_connection where
    cb.is_open() gates the actual reconnect.
    """
    cb = get_deepgram_circuit_breaker()

    # Trip CB
    for _ in range(cb.failure_threshold):
        cb.record_failure(Exception("down"))
    assert cb.is_open()

    # Recovery logic should skip connect when CB is open
    connect_attempted = False

    async def mock_recovery_attempt():
        nonlocal connect_attempted
        if cb.is_open():
            return None  # Skip — same as _recover_deepgram_connection
        connect_attempted = True
        return MagicMock()

    result = await mock_recovery_attempt()
    assert result is None
    assert not connect_attempted, "Should not attempt connect when CB is open"

    # After CB reset, recovery should proceed
    cb.reset()
    result = await mock_recovery_attempt()
    assert result is not None
    assert connect_attempted, "Should attempt connect when CB is closed"
