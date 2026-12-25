"""Exercise the local bridge without making upstream model calls."""

from types import SimpleNamespace

import httpx
import pytest

from cckit import ModelConfig
from cckit._engine import model_bridge


class ProviderError(Exception):
    def __init__(self, status):
        super().__init__('private SDK dump')
        self.status_code = status
        self.body = {'error': {'message': 'Invalid tools[1].function.parameters\nprivate debug data'}}
        self.response = httpx.Response(status, headers={'Retry-After': '8'} if status == 429 else {})


async def request(monkeypatch, create, stream):
    sdk = SimpleNamespace(anthropic=SimpleNamespace(messages=SimpleNamespace(acreate=create)))
    monkeypatch.setattr(model_bridge, '_load_litellm', lambda: sdk)
    bridge = model_bridge.LiteLLMAnthropicBridge(
        ModelConfig(model='example', base_url='https://example.com/v1', api_key='dummy')
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=bridge._build_app()), base_url='http://test'
    ) as client:
        return await client.post('/v1/messages', json={
            'model': 'example', 'messages': [{'role': 'user', 'content': 'test'}],
            'max_tokens': 10, 'stream': stream,
        })


@pytest.mark.asyncio
@pytest.mark.parametrize('stream', [True, False])
@pytest.mark.parametrize('status,kind', [(400,'invalid_request_error'), (401,'authentication_error'),
    (403,'permission_error'), (429,'rate_limit_error'), (503,'api_error')])
async def test_http_status_before_first_byte(monkeypatch, stream, status, kind):
    async def create(**kwargs):
        raise ProviderError(status)

    response = await request(monkeypatch, create, stream)
    assert response.status_code == status
    assert response.json()['error'] == {'type': kind, 'message': 'Invalid tools[1].function.parameters'}
    if status in (400,401,403):
        assert response.headers['x-should-retry'] == 'false'
    if status == 429:
        assert response.headers['retry-after'] == '8'


@pytest.mark.asyncio
@pytest.mark.parametrize('started', [True, False])
async def test_iterator_failure(monkeypatch, started):
    async def chunks():
        if started:
            yield b'event: message_start\ndata: {}\n\n'
        raise ProviderError(400)

    async def create(**kwargs):
        return chunks()

    response = await request(monkeypatch, create, True)
    assert response.status_code == (200 if started else 400)
    assert ('event: error' in response.text) == started
    assert 'invalid_request_error' in response.text
    assert 'private' not in response.text


@pytest.mark.asyncio
async def test_normal_stream(monkeypatch):
    async def chunks():
        yield b'event: message_start\ndata: {}\n\n'
        yield b'event: message_stop\ndata: {}\n\n'

    async def create(**kwargs):
        return chunks()

    response = await request(monkeypatch, create, True)
    assert response.status_code == 200
    assert response.text == 'event: message_start\ndata: {}\n\nevent: message_stop\ndata: {}\n\n'
