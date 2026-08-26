"""Recovery behavior when an LLM returns malformed JSON before a retry."""

from phase1 import script_generator


class _Client:
    def __init__(self):
        self.calls = 0

    def complete_json(self, _system, _messages):
        self.calls += 1
        if self.calls == 1:
            raise ValueError("Model did not return valid JSON")
        raise RuntimeError("stop after verifying recovery retry")


def test_phase1_retries_after_malformed_json(monkeypatch):
    client = _Client()
    input_data = type("Input", (), {"model_dump_json": lambda _self, **_kwargs: "{}"})()
    monkeypatch.setattr(script_generator, "MASTER_SCRIPT_JSON_SCHEMA", "{}")

    try:
        script_generator.generate_master_script(input_data, client=client, max_retries=1)
    except RuntimeError as error:
        assert str(error) == "stop after verifying recovery retry"

    assert client.calls == 2
