import sys
from unittest.mock import MagicMock

# Create a minimal fake pydantic
pydantic_mock = MagicMock()
class BaseModel:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
pydantic_mock.BaseModel = BaseModel
pydantic_mock.Field = MagicMock()
pydantic_mock.TypeAdapter = MagicMock()
pydantic_mock.model_validator = lambda mode: lambda f: f
pydantic_mock.field_serializer = lambda *args, **kwargs: lambda f: f
pydantic_mock.ConfigDict = MagicMock()

# Comprehensive Mocking
sys.modules["pydantic"] = pydantic_mock
sys.modules["typing_extensions"] = MagicMock()
sys.modules["starlette"] = MagicMock()
sys.modules["starlette.applications"] = MagicMock()
sys.modules["starlette.responses"] = MagicMock()
sys.modules["starlette.requests"] = MagicMock()
sys.modules["starlette.routing"] = MagicMock()
sys.modules["starlette.types"] = MagicMock()
sys.modules["sse_starlette"] = MagicMock()
sys.modules["sse_starlette.sse"] = MagicMock()

import pytest

# Mock common.types to avoid issues with Union and Annotated during import
common_types_mock = MagicMock()
sys.modules["common.types"] = common_types_mock

from common.server.utils import (
    are_modalities_compatible,
    new_incompatible_types_error,
    new_not_implemented_error,
)

@pytest.mark.parametrize(
    "server_modes, client_modes, expected",
    [
        # Client modes is None or empty -> True
        (["text"], None, True),
        (["text"], [], True),

        # Server modes is None or empty -> True
        (None, ["text"], True),
        ([], ["text"], True),

        # Overlapping modes -> True
        (["text", "image"], ["text"], True),
        (["text"], ["text", "audio"], True),
        (["image", "audio"], ["audio", "video"], True),

        # Non-overlapping modes -> False
        (["text"], ["image"], False),
        (["image"], ["audio", "video"], False),

        # Both None or empty -> True (based on logic: client check first, then server check)
        (None, None, True),
        ([], [], True),
    ],
)
def test_are_modalities_compatible(server_modes, client_modes, expected):
    assert are_modalities_compatible(server_modes, client_modes) == expected

def test_new_incompatible_types_error(monkeypatch):
    mock_response = MagicMock()

    # We need to mock where it's USED, which is common.server.utils
    import common.server.utils as utils
    monkeypatch.setattr(utils, "JSONRPCResponse", MagicMock(return_value=mock_response))
    monkeypatch.setattr(utils, "ContentTypeNotSupportedError", MagicMock(return_value="incompatible"))

    request_id = "test-id-123"
    response = new_incompatible_types_error(request_id)

    utils.JSONRPCResponse.assert_called_once_with(id=request_id, error=utils.ContentTypeNotSupportedError())
    assert response == mock_response

def test_new_not_implemented_error(monkeypatch):
    mock_response = MagicMock()

    import common.server.utils as utils
    monkeypatch.setattr(utils, "JSONRPCResponse", MagicMock(return_value=mock_response))
    monkeypatch.setattr(utils, "UnsupportedOperationError", MagicMock(return_value="unsupported"))

    request_id = 456
    response = new_not_implemented_error(request_id)

    utils.JSONRPCResponse.assert_called_once_with(id=request_id, error=utils.UnsupportedOperationError())
    assert response == mock_response
