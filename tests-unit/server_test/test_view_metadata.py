import struct
from unittest.mock import MagicMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

import comfy.utils
import folder_paths
import server


TRUNCATED_HEADER = struct.pack("<Q", 64) + b'{"__metadata__":'


@pytest.fixture
def prompt_server():
    prompt_server = server.PromptServer(None, MagicMock(enabled=False))
    prompt_server.add_routes()
    return prompt_server


@pytest.mark.parametrize(
    "data",
    [b"", b"abc", TRUNCATED_HEADER],
    ids=["empty", "short_length", "truncated_header"],
)
def test_safetensors_header_short_read_returns_none(tmp_path, data):
    path = tmp_path / "broken.safetensors"
    path.write_bytes(data)

    assert comfy.utils.safetensors_header(str(path)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "data",
    [b"abc", TRUNCATED_HEADER],
    ids=["short_length", "truncated_header"],
)
async def test_view_metadata_short_safetensors_returns_404(tmp_path, monkeypatch, prompt_server, data):
    path = tmp_path / "broken.safetensors"
    path.write_bytes(data)
    monkeypatch.setattr(folder_paths, "get_full_path", lambda folder_name, filename: str(path))

    async with TestClient(TestServer(prompt_server.app)) as client:
        response = await client.get(
            "/view_metadata/models", params={"filename": "broken.safetensors"}
        )
        assert response.status == 404


@pytest.mark.asyncio
async def test_view_metadata_valid_safetensors_returns_metadata(tmp_path, monkeypatch, prompt_server):
    header = b'{"__metadata__": {"a": "b"}}'
    path = tmp_path / "valid.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header)
    monkeypatch.setattr(folder_paths, "get_full_path", lambda folder_name, filename: str(path))

    async with TestClient(TestServer(prompt_server.app)) as client:
        response = await client.get(
            "/view_metadata/models", params={"filename": "valid.safetensors"}
        )
        assert response.status == 200
        assert await response.json() == {"a": "b"}
