"""No external connection: a fake HTTPS transport reaches the real ASGI app in memory."""

import base64
import http.client
import json
import ssl

import pytest
from starlette.testclient import TestClient
from wasmtime import wat2wasm

from evermind.sandbox import run_local, run_remote
from evermind.sandbox.worker import create_app

ADD = '(module (func (export "run") (param i32 i32) (result i32) local.get 0 local.get 1 i32.add))'
TOKEN = "test_token_only_" * 3
HOST = "vm.example.test"
ENDPOINT = f"https://{HOST}/v1/run"
AUTH = {"Authorization": "Bearer " + TOKEN}


def test_only_integer_exports_in_fresh_stores():
    assert run_local(ADD, [3, -4]) == [-1]
    pair = '(module (func (export "pair") (result i32 i64) i32.const 7 i64.const -8))'
    assert run_local(pair, [], function="pair") == [7, -8]
    memory = """(module (memory 1) (func (export "run") (result i32)
                i32.const 1 memory.grow))"""
    assert run_local(memory, []) == [-1]
    counter = """(module (global $c (mut i32) (i32.const 0))
                (func (export "run") (result i32)
                global.get $c i32.const 1 i32.add global.set $c global.get $c))"""
    assert run_local(counter, []) == run_local(counter, []) == [1]


@pytest.mark.parametrize(
    "program,args",
    [
        ("invalid-input", []),
        (" " * 9000, []),
        ("(module)", []),
        ('(module (import "host" "f" (func)) (func (export "run") (result i32) i32.const 1))', []),
        ('(module (memory 2) (func (export "run") (result i32) i32.const 2))', []),
        ('(module (func (export "run")(result i32)(loop $l br $l) i32.const 0))', []),
        ('(module (func (export "run")(result f32) f32.const 1))', []),
        ('(module (func (export "run") (result i32) unreachable))', []),
        (ADD, [1, True]),
        (ADD, [1, 2**31]),
        (ADD, [1]),
        (ADD, [1] * 17),
    ],
)
def test_no_imports_invalid_budget_or_signature(program, args):
    with pytest.raises(ValueError):
        run_local(program, args)


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setenv("EVERMIND_WORKER_TOKEN", TOKEN)
    monkeypatch.setenv("EVERMIND_WORKER_ENDPOINT", ENDPOINT)
    with TestClient(create_app(), base_url="https://" + HOST) as client:
        yield client


def test_worker_requires_credential(monkeypatch):
    monkeypatch.delenv("EVERMIND_WORKER_TOKEN", raising=False)
    with pytest.raises(ValueError):
        create_app()


def test_worker_rechecks_body_and_module(worker):
    assert worker.post("/v1/run", json={}).status_code == 401
    assert worker.post("http://vm.example.test/v1/run", json={}, headers=AUTH).status_code == 401
    assert worker.post("/v1/run", json={"x": "x" * 12500}, headers=AUTH).status_code == 413
    job = {"module": base64.b64encode(wat2wasm(ADD)).decode(), "args": [8, 9], "function": "run"}
    assert worker.post("/v1/run", json=job, headers=AUTH).json() == {"result": [17]}
    assert worker.post("/v1/run", json=dict(job, prompt="private"), headers=AUTH).status_code == 422
    assert worker.post("/v1/run", json=dict(job, args=[0, False]), headers=AUTH).status_code == 422
    module = '(module (import "host" "f" (func)) (func (export "run") (result i32) i32.const 1))'
    job["module"] = base64.b64encode(wat2wasm(module)).decode()
    response = worker.post("/v1/run", json=job, headers=AUTH)
    assert response.status_code == 422 and response.json() == {"error": "invalid_job"}


def test_remote_approval_and_endpoint_checks_before_any_transport(monkeypatch):
    monkeypatch.setenv("EVERMIND_WORKER_ENDPOINT", ENDPOINT)

    def never(*args, **kwargs):
        pytest.fail("attempted network")

    monkeypatch.setattr(http.client, "HTTPSConnection", never)
    with pytest.raises(PermissionError):
        run_remote(ADD, [1, 2], endpoint=ENDPOINT, token=TOKEN)
    with pytest.raises(PermissionError):
        run_remote(ADD, [1, 2], endpoint=ENDPOINT + "other", token=TOKEN, approved=True)
    with pytest.raises(ValueError):
        run_remote(ADD, [1, 2], endpoint=ENDPOINT, token="short", approved=True)
    for url in (
        "http://vm.example.test/v1/run",
        "https://u:p@vm.example.test/v1/run",
        ENDPOINT + "?notes=1",
        ENDPOINT + "#credentials",
    ):
        monkeypatch.setenv("EVERMIND_WORKER_ENDPOINT", url)
        with pytest.raises(ValueError):
            run_remote(ADD, [1, 2], endpoint=url, token=TOKEN, approved=True)


def test_remote_worker_roundtrip_and_bad_responses(worker, monkeypatch):
    class Transport:
        responses = []
        sent = []

        def __init__(self, host, port, *, timeout, context):
            assert host == HOST and port is None and timeout > 0
            assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname

        def request(self, method, path, body, headers):
            assert method == "POST" and path == "/v1/run"
            assert set(json.loads(body)) == {"module", "args", "function"}
            self.sent.append(body)
            response = worker.post(path, content=body, headers=headers)
            self.status, self.data = (
                self.responses.pop() if self.responses else (response.status_code, response.content)
            )

        def getresponse(self):
            return self

        def getheader(self, name):
            return "application/json"

        def read(self, size):
            return self.data[:size]

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", Transport)

    def run():
        return run_remote(
            ";; not sent\n" + ADD, [40, 2], endpoint=ENDPOINT, token=TOKEN, approved=True
        )

    assert run() == [42] and len(Transport.sent) == 1
    for status, body in [
        (307, b"redirect"),
        (200, b" " * 2048),
        (200, b'{"result":[false]}'),
        (200, b'{"result":[42],"extra":"bad"}'),
        (200, b'{"result":[2147483648]}'),
    ]:
        Transport.responses.append((status, body))
        with pytest.raises(ValueError):
            run()
    assert len(Transport.sent) == 6
