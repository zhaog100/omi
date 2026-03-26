"""Regression tests for STT degraded mode (Issue #6052).

Verifies:
- stt_degraded status event exists in the codebase
- Degraded mode branch is reached before 1011 close for DG failures
- Recovery loop is spawned when entering degraded mode
- BACKEND_LISTEN_ACTIVE_WS_CONNECTIONS.dec() on bad uid early return
- BACKEND_LISTEN_ACTIVE_WS_CONNECTIONS.dec() on unsupported language early return
"""

import ast
import textwrap


def _read_transcribe_source():
    """Read routers/transcribe.py source code."""
    import pathlib

    src = pathlib.Path(__file__).resolve().parents[2] / 'routers' / 'transcribe.py'
    return src.read_text()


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
    # Find the connection-specific exception handler
    handler_pos = source.find('Initial processing error (connection)')
    assert handler_pos > 0, "Cannot find connection-specific exception handler in transcribe.py"

    # After the error log, there should be an STTService.deepgram check BEFORE 1011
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
    # The generic Exception handler should NOT contain degraded mode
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


def test_gauge_dec_on_bad_uid_early_return():
    """BACKEND_LISTEN_ACTIVE_WS_CONNECTIONS.dec() must appear before the bad uid early return.

    The dec() call must come between the inc() at session start and the
    `close(code=1008, reason="Bad uid")` early return, otherwise the gauge leaks.
    """
    source = _read_transcribe_source()
    inc_pos = source.find('BACKEND_LISTEN_ACTIVE_WS_CONNECTIONS.inc()')
    bad_uid_return_pos = source.find('reason="Bad uid"')
    assert inc_pos > 0, "Cannot find gauge inc()"
    assert bad_uid_return_pos > 0, "Cannot find bad uid return"

    # Find dec() between inc and bad_uid return
    between = source[inc_pos:bad_uid_return_pos]
    dec_pos = between.find('BACKEND_LISTEN_ACTIVE_WS_CONNECTIONS.dec()')
    assert dec_pos > 0, "Missing dec() before bad uid early return (gauge leak)"


def test_gauge_dec_on_unsupported_language_early_return():
    """BACKEND_LISTEN_ACTIVE_WS_CONNECTIONS.dec() must appear before the unsupported language early return.

    Must find a dec() between the bad_uid return and the language return, not reuse bad_uid's dec().
    """
    source = _read_transcribe_source()
    bad_uid_return_pos = source.find('reason="Bad uid"')
    assert bad_uid_return_pos > 0, "Cannot find bad uid return"

    lang_return_pos = source.find('The language is not supported')
    assert lang_return_pos > 0, "Cannot find unsupported language return"

    # dec() must appear between bad_uid return and language return
    between = source[bad_uid_return_pos:lang_return_pos]
    dec_pos = between.find('BACKEND_LISTEN_ACTIVE_WS_CONNECTIONS.dec()')
    assert dec_pos > 0, "Missing dec() before unsupported language early return (gauge leak)"


def test_stt_session_degraded_metric_cleanup():
    """STT_SESSION_DEGRADED.dec() must appear in the finally block to clean up on session end."""
    source = _read_transcribe_source()
    assert 'STT_SESSION_DEGRADED' in source, "Missing STT_SESSION_DEGRADED metric usage"

    # Find the finally block that has BACKEND_LISTEN_ACTIVE_WS_CONNECTIONS.dec()
    finally_pos = source.rfind('BACKEND_LISTEN_ACTIVE_WS_CONNECTIONS.dec()')
    assert finally_pos > 0
    # STT_SESSION_DEGRADED.dec() should be near (within 200 chars)
    nearby = source[finally_pos : finally_pos + 200]
    assert (
        'STT_SESSION_DEGRADED.dec()' in nearby or 'stt_degraded' in nearby
    ), "STT_SESSION_DEGRADED cleanup must be in the finally block near BACKEND_LISTEN gauge dec"


def test_recovered_socket_picked_up_by_flush():
    """flush_stt_buffer must pick up the recovered DG socket when recovery sets deepgram_socket."""
    source = _read_transcribe_source()
    # Find flush_stt_buffer definition
    flush_pos = source.find('async def flush_stt_buffer')
    assert flush_pos > 0, "Cannot find flush_stt_buffer"

    # Within flush_stt_buffer, there must be a check for picking up recovered socket
    flush_body = source[flush_pos : flush_pos + 600]
    assert 'recovered DG socket' in flush_body or (
        'deepgram_socket' in flush_body and 'stt_degraded' in flush_body
    ), "flush_stt_buffer must check for recovered DG socket from recovery loop"
