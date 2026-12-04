from __future__ import annotations

import time
from functools import partial

import httpx2
import pytest
from openai import APITimeoutError

import unikin


def test_messages_are_read_oldest_first_and_capped_per_cycle(config):
    for index in range(unikin.MAX_INBOX_PER_CYCLE + 2):
        unikin.post_message(config, f"Nachricht {index}", "Test")

    inbox = unikin.read_inbox(config)

    assert [message["text"] for _, message in inbox] == [
        f"Nachricht {index}" for index in range(unikin.MAX_INBOX_PER_CYCLE)
    ]


def test_overlong_message_is_rejected(config):
    with pytest.raises(ValueError):
        unikin.post_message(config, "x" * (unikin.MAX_MESSAGE_CHARS + 1), "Test")


def test_unreadable_message_is_set_aside(config):
    directory = unikin.inbox_dir(config)
    directory.mkdir(parents=True)
    (directory / "kaputt.json").write_text("{kein json", encoding="utf-8")
    good = unikin.post_message(config, "lesbar", "Test")

    assert [message["id"] for _, message in unikin.read_inbox(config)] == [good["id"]]
    assert (directory / "kaputt.rejected").exists()


def test_cycle_delivers_message_and_records_reply(config, fake_model):
    fake_model.payload["reply"] = "Hallo zurück"
    message = unikin.post_message(config, "Wie geht es dir?", "Test")
    state = unikin.load_memory(config)

    unikin.run_cycle(config, fake_model, state, unikin.read_inbox(config))

    assert [m["text"] for m in fake_model.user_payload()["inbox"]] == ["Wie geht es dir?"]
    entry = unikin.load_memory(config)["journal"][-1]
    assert entry["inbox_ids"] == [message["id"]]
    assert entry["inbox"][0]["sender"] == "Test"
    assert entry["reply"] == "Hallo zurück"
    assert not list(unikin.inbox_dir(config).glob("*.json"))


def test_message_stays_in_inbox_when_model_is_unreachable(config, fake_model):
    fake_model.error = ConnectionError("LM Studio nicht erreichbar")
    message = unikin.post_message(config, "Bist du da?", "Test")
    state = unikin.load_memory(config)

    unikin.run_cycle(config, fake_model, state, unikin.read_inbox(config))

    entry = unikin.load_memory(config)["journal"][-1]
    assert "inbox_ids" not in entry
    assert [m["id"] for _, m in unikin.read_inbox(config)] == [message["id"]]


def test_timeout_ends_cycle_without_retry(config, fake_model):
    # Nach einem Timeout kann LM Studio die abgebrochene Anfrage noch rechnen: kein zweiter Versuch.
    fake_model.error = APITimeoutError(request=httpx2.Request("POST", config.openai_base_url))
    message = unikin.post_message(config, "Bist du da?", "Test")
    state = unikin.load_memory(config)

    unikin.run_cycle(config, fake_model, state, unikin.read_inbox(config))

    assert len(fake_model.requests) == 1
    entry = unikin.load_memory(config)["journal"][-1]
    assert entry["parse_failed"] is True
    assert [m["id"] for _, m in unikin.read_inbox(config)] == [message["id"]]


def test_connection_error_is_retried(config, fake_model):
    fake_model.error = ConnectionError("LM Studio nicht erreichbar")
    state = unikin.load_memory(config)

    unikin.run_cycle(config, fake_model, state, [])

    assert len(fake_model.requests) == unikin.MAX_RETRIES


def test_trigger_without_text_is_not_shown_to_model(config, fake_model):
    trigger = unikin.post_message(config, "", "Test")
    state = unikin.load_memory(config)

    unikin.run_cycle(config, fake_model, state, unikin.read_inbox(config))

    assert fake_model.user_payload()["inbox"] == []
    entry = unikin.load_memory(config)["journal"][-1]
    assert entry["inbox_ids"] == [trigger["id"]]
    assert "inbox" not in entry


def test_wait_wakes_early_only_for_new_messages(config):
    stop = unikin.GracefulExit()
    old = unikin.post_message(config, "schon gesehen", "Test")
    wake = partial(unikin.has_new_messages, config, {old["id"]})

    started = time.monotonic()
    assert stop.wait(0.3, wake=wake) is False
    assert time.monotonic() - started >= 0.3

    unikin.post_message(config, "neu", "Test")
    started = time.monotonic()
    assert stop.wait(5.0, wake=wake, min_seconds=0.2) is False
    assert 0.2 <= time.monotonic() - started < 2.0


def test_long_min_interval_does_not_delay_messages(monkeypatch, tmp_path):
    # Seltene eigene Zyklen sollen step nicht in den Timeout treiben: Nachrichten wecken weiter nach 5 s.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WAKE_MIN_SECONDS", raising=False)
    monkeypatch.setenv("MIN_INTERVAL_SECONDS", "300")
    monkeypatch.setenv("MAX_INTERVAL_SECONDS", "300")
    config = unikin.load_config()
    assert config.min_interval == 300
    assert config.wake_min_interval == unikin.DEFAULT_WAKE_MIN_SECONDS

    monkeypatch.setenv("WAKE_MIN_SECONDS", "0")
    assert unikin.load_config().wake_min_interval == 0

    # Nie später als ein eigener Zyklus: höchstens MIN_INTERVAL_SECONDS.
    monkeypatch.setenv("MIN_INTERVAL_SECONDS", "2")
    monkeypatch.setenv("WAKE_MIN_SECONDS", "60")
    assert unikin.load_config().wake_min_interval == 2
