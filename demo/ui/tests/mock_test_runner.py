import sys
import os
import unittest
from unittest.mock import MagicMock

# Define Mock Classes
class MockBaseModel:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
    def model_dump(self, **kwargs):
        return self.__dict__
    @classmethod
    def model_validate(cls, obj):
        return obj

# Create Mock Modules
mock_pydantic = MagicMock()
mock_pydantic.BaseModel = MockBaseModel
sys.modules["pydantic"] = mock_pydantic

# Other dependencies
m = MagicMock()
sys.modules["fastapi"] = m
sys.modules["uvicorn"] = m
sys.modules["mesop"] = m

class MockPart:
    def __init__(self, **kwargs):
        self.text = kwargs.get('text', None)
        self.inline_data = kwargs.get('inline_data', None)
        self.file_data = kwargs.get('file_data', None)
        self.video_metadata = kwargs.get('video_metadata', None)
        self.thought = kwargs.get('thought', None)
        self.executable_code = kwargs.get('executable_code', None)
        self.function_call = kwargs.get('function_call', None)
        self.function_response = kwargs.get('function_response', None)
    @staticmethod
    def from_text(text): return MockPart(text=text)
    @staticmethod
    def from_uri(file_uri, mime_type): return MockPart(file_data=MockFileData(file_uri=file_uri, mime_type=mime_type))

class MockFileData:
    def __init__(self, file_uri, mime_type):
        self.file_uri = file_uri
        self.mime_type = mime_type

class MockContent:
    def __init__(self, parts=None, role=None):
        self.parts = parts
        self.role = role

class MockFunctionResponse(MockBaseModel):
    def __init__(self, name, response):
        self.name = name
        self.response = response

mock_genai_types = MagicMock()
mock_genai_types.Part = MockPart
mock_genai_types.Content = MockContent
mock_genai_types.FileData = MockFileData
mock_genai_types.FunctionResponse = MockFunctionResponse
sys.modules["google.genai"] = MagicMock()
sys.modules["google.genai.types"] = mock_genai_types

sys.modules["google"] = m
sys.modules["google.adk"] = m
sys.modules["google.adk.sessions.in_memory_session_service"] = m
sys.modules["google.adk.memory.in_memory_memory_service"] = m
sys.modules["google.adk.artifacts"] = m
sys.modules["google.adk.events.event"] = m
sys.modules["google.adk.events.event_actions"] = m

sys.modules["utils.agent_card"] = MagicMock()
sys.modules["hosts.multiagent.host_agent"] = MagicMock()
sys.modules["service.server.test_image"] = MagicMock()
sys.modules["httpx"] = MagicMock()
sys.modules["httpx_sse"] = MagicMock()
sys.modules["hosts.multiagent.remote_agent_connection"] = MagicMock()

# Mock types
mock_common_types = MagicMock()
mock_common_types.Message = type("Message", (MockBaseModel,), {})
mock_common_types.TextPart = type("TextPart", (MockBaseModel,), {"type": "text"})
mock_common_types.FilePart = type("FilePart", (MockBaseModel,), {"type": "file"})
mock_common_types.DataPart = type("DataPart", (MockBaseModel,), {"type": "data"})
mock_common_types.FileContent = type("FileContent", (MockBaseModel,), {})
sys.modules["common.types"] = mock_common_types

mock_service_types = MagicMock()
mock_service_types.Conversation = type("Conversation", (MockBaseModel,), {})
mock_service_types.Event = type("Event", (MockBaseModel,), {})
sys.modules["service.types"] = mock_service_types

# Set up PYTHONPATH
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(repo_root, "samples/python"))
sys.path.insert(0, os.path.join(repo_root, "demo/ui"))

if __name__ == "__main__":
    import demo.ui.tests.test_adk_host_manager
    from service.server.adk_host_manager import ADKHostManager

    demo.ui.tests.test_adk_host_manager.ADKHostManager = ADKHostManager
    demo.ui.tests.test_adk_host_manager.TextPart = mock_common_types.TextPart
    demo.ui.tests.test_adk_host_manager.FilePart = mock_common_types.FilePart
    demo.ui.tests.test_adk_host_manager.DataPart = mock_common_types.DataPart
    demo.ui.tests.test_adk_host_manager.types = mock_genai_types

    from demo.ui.tests.test_adk_host_manager import ADKHostManagerTest
    suite = unittest.TestLoader().loadTestsFromTestCase(ADKHostManagerTest)
    runner = unittest.TextTestRunner()
    result = runner.run(suite)
    sys.exit(not result.wasSuccessful())
