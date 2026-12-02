from types import SimpleNamespace

import pytest

from referee.llm import GeminiLLM, LLMResponse, MockLLM, load_llm, parse_json
from referee.types import Usage


def test_mock_replays_in_order():
    llm = MockLLM(["first", "second"])
    msgs = [{"role": "user", "content": "hi"}]
    r1 = llm.complete("sys", msgs)
    r2 = llm.complete("sys2", msgs, json_mode=True)
    assert isinstance(r1, LLMResponse)
    assert (r1.text, r2.text) == ("first", "second")
    assert len(llm.calls) == 2
    assert llm.calls[1]["system"] == "sys2"
    assert llm.calls[1]["messages"] == msgs
    assert llm.calls[1]["json_mode"] is True
    assert r1.usage.calls == 1

    fn = MockLLM(lambda system, messages: f"{system}:{len(messages)}")
    assert fn.complete("s", msgs).text == "s:1"


def test_parse_json_strips_fences():
    assert parse_json('```json {"a":1} ```') == {"a": 1}
    assert parse_json('```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}
    assert parse_json('Here you go: {"a": {"b": 2}} thanks') == {"a": {"b": 2}}
    assert parse_json("[1, 2]") == [1, 2]


def test_parse_json_raises_on_prose():
    with pytest.raises(ValueError):
        parse_json("I think the data looks fine, no issues.")
    with pytest.raises(ValueError):
        parse_json("")


class FakeRateLimit(Exception):
    def __init__(self):
        super().__init__("429 RESOURCE_EXHAUSTED")
        self.code = 429


class FakeModels:
    def __init__(self, failures: int):
        self.failures = failures
        self.attempts = 0
        self.kwargs = []

    def generate_content(self, **kwargs):
        self.attempts += 1
        self.kwargs.append(kwargs)
        if self.attempts <= self.failures:
            raise FakeRateLimit()
        return SimpleNamespace(
            text='{"ok": true}',
            usage_metadata=SimpleNamespace(
                prompt_token_count=1000, candidates_token_count=200, thoughts_token_count=300
            ),
        )


def test_gemini_retries_on_429():
    models = FakeModels(failures=2)
    sleeps: list[float] = []
    llm = GeminiLLM(
        "some-model-id",
        price_in=1.0,
        price_out=2.0,
        client=SimpleNamespace(models=models),
        sleep=sleeps.append,
    )
    r = llm.complete(
        "be terse",
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "q2"}],
        json_mode=True,
    )
    assert models.attempts == 3
    assert len(sleeps) == 2 and sleeps[0] < sleeps[1]
    assert r.text == '{"ok": true}'
    assert r.usage.input_tokens == 1000
    assert r.usage.output_tokens == 500  # candidates + thoughts
    assert r.usage.cost_usd == pytest.approx(1000 / 1e6 * 1.0 + 500 / 1e6 * 2.0)
    assert r.usage.calls == 1
    kw = models.kwargs[-1]
    assert kw["model"] == "some-model-id"
    assert [c["role"] for c in kw["contents"]] == ["user", "model", "user"]
    assert kw["config"].response_mime_type == "application/json"


def test_gemini_gives_up_after_max_retries():
    models = FakeModels(failures=10)
    llm = GeminiLLM("m", max_retries=2, price_in=0, price_out=0, client=SimpleNamespace(models=models), sleep=lambda s: None)
    with pytest.raises(FakeRateLimit):
        llm.complete("s", [{"role": "user", "content": "q"}])
    assert models.attempts == 3


def test_gemini_does_not_retry_client_errors():
    class BadRequest(Exception):
        code = 400

    class M:
        attempts = 0

        def generate_content(self, **kw):
            M.attempts += 1
            raise BadRequest()

    llm = GeminiLLM("m", price_in=0, price_out=0, client=SimpleNamespace(models=M()), sleep=lambda s: None)
    with pytest.raises(BadRequest):
        llm.complete("s", [{"role": "user", "content": "q"}])
    assert M.attempts == 1


def test_usage_accumulates():
    a = Usage(input_tokens=1, output_tokens=2, cost_usd=0.5, latency_s=1.0, calls=1)
    b = Usage(input_tokens=10, output_tokens=20, cost_usd=0.25, latency_s=2.0, calls=2)
    assert a + b == Usage(input_tokens=11, output_tokens=22, cost_usd=0.75, latency_s=3.0, calls=3)
    total = Usage()
    total += a
    assert total == a


def test_load_llm_mock():
    assert load_llm("mock").name == "mock"
    with pytest.raises(ValueError):
        load_llm("nosuchprovider:whatever")


# --- OpenAI-compatible client (injected transport; no network) ---------------------------------------

def _openai_reply(text="ok", pin=11, pout=7):
    return {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": pin, "completion_tokens": pout}}


def test_openai_compat_sends_chat_completions_and_reads_usage():
    from referee.llm import OpenAICompatLLM

    seen = {}

    def post(url, headers, payload, timeout_s):
        seen.update(url=url, headers=headers, payload=payload)
        return _openai_reply('{"a": 1}')

    llm = OpenAICompatLLM("some-model", api_key="k", base_url="http://localhost:9/v1/", post=post,
                          price_in=1.0, price_out=2.0)
    r = llm.complete("be brief", [{"role": "user", "content": "hi"}], json_mode=True)
    assert seen["url"] == "http://localhost:9/v1/chat/completions"
    assert seen["headers"] == {"Authorization": "Bearer k"}
    assert seen["payload"]["messages"][0] == {"role": "system", "content": "be brief"}
    assert seen["payload"]["messages"][1] == {"role": "user", "content": "hi"}
    assert seen["payload"]["response_format"] == {"type": "json_object"}
    assert r.text == '{"a": 1}' and (r.usage.input_tokens, r.usage.output_tokens, r.usage.calls) == (11, 7, 1)
    assert r.usage.cost_usd == (11 * 1.0 + 7 * 2.0) / 1_000_000


def test_openai_compat_retries_on_429_then_succeeds_and_not_on_400():
    from referee.llm import OpenAICompatLLM, _HTTPStatus

    calls, sleeps = [], []

    def flaky(url, headers, payload, timeout_s):
        calls.append(1)
        if len(calls) < 3:
            raise _HTTPStatus(429, "slow down")
        return _openai_reply()

    llm = OpenAICompatLLM("m", api_key="k", post=flaky, sleep=sleeps.append)
    assert llm.complete("s", [{"role": "user", "content": "x"}]).text == "ok"
    assert len(calls) == 3 and sleeps == [2.0, 4.0]

    def bad(url, headers, payload, timeout_s):
        raise _HTTPStatus(400, "bad request")

    import pytest
    with pytest.raises(_HTTPStatus):
        OpenAICompatLLM("m", api_key="k", post=bad, sleep=sleeps.append).complete("s", [])


def test_load_llm_openai_spec(monkeypatch):
    from referee.llm import OpenAICompatLLM, load_llm
    import pytest

    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1")
    llm = load_llm("openai:local-model")
    assert isinstance(llm, OpenAICompatLLM) and llm.base_url == "http://127.0.0.1:1234/v1" and llm.name == "openai:local-model"
    with pytest.raises(ValueError):
        load_llm("openai:")
