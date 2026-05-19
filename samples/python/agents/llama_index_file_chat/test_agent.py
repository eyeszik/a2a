import sys
import asyncio
from unittest.mock import MagicMock


# Create a robust mock for Pydantic BaseModel
class MockBaseModel:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


sys.modules["pydantic"] = MagicMock()
sys.modules["pydantic"].BaseModel = MockBaseModel
sys.modules["pydantic"].Field = MagicMock()


# Dummy workflow components
class DummyWorkflow:
    def __init__(self, *args, **kwargs):
        pass


def dummy_step(func):
    return func


class DummyEvent(MockBaseModel):
    pass


class DummyStopEvent(MockBaseModel):
    pass


sys.modules["llama_index"] = MagicMock()
sys.modules["llama_index.core"] = MagicMock()
sys.modules["llama_index.core.workflow"] = MagicMock(
    Workflow=DummyWorkflow, step=dummy_step, Event=DummyEvent, StopEvent=DummyStopEvent
)
sys.modules["llama_index.core.llms"] = MagicMock()
sys.modules["llama_index.llms.gemini"] = MagicMock()
sys.modules["llama_index.llms.google_genai"] = MagicMock()
sys.modules["llama_parse"] = MagicMock()
sys.modules["llama_cloud_services"] = MagicMock()
sys.modules["llama_cloud_services.parse"] = MagicMock()

# Mock common types
import types  # noqa: E402

common_types = types.ModuleType("common.types")
common_types.ParseEvent = DummyEvent


class MockChatEvent(MockBaseModel):
    msg: str = ""


common_types.ChatEvent = MockChatEvent
common_types.InputEvent = DummyEvent


class MockChatResponseEvent(DummyStopEvent):
    response: str = ""
    citations: dict = {}


common_types.ChatResponseEvent = MockChatResponseEvent


class MockLogEvent(MockBaseModel):
    msg: str = ""


common_types.LogEvent = MockLogEvent
common_types.ChatMessage = MockBaseModel

sys.modules["common.types"] = common_types
sys.modules["common.server.utils"] = MagicMock()
sys.modules["common.server.server"] = MagicMock()

# Now import ParseAndChat
from agents.llama_index_file_chat.agent import ParseAndChat  # noqa: E402


class MockCitation:
    def __init__(self, citation_number, line_numbers):
        self.citation_number = citation_number
        self.line_numbers = line_numbers


class MockResponseObj:
    def __init__(self, response_text, citations):
        self.response = response_text
        self.citations = citations


class MockResponse:
    def __init__(self, raw):
        self.raw = raw


class MockSLLM:
    def __init__(self, response_obj):
        self.response_obj = response_obj

    async def achat(self, messages):
        return MockResponse(self.response_obj)


class MockContext:
    def __init__(self, document_text):
        self.document_text = document_text
        self.messages = []
        self.events = []

    async def get(self, key, default=None):
        if key == "document_text":
            return self.document_text
        elif key == "messages":
            return self.messages
        return default

    async def set(self, key, value):
        if key == "messages":
            self.messages = value

    def write_event_to_stream(self, event):
        self.events.append(event)


def run_async(coro):
    return asyncio.run(coro)


def test_chat_valid_citations():
    agent = ParseAndChat()
    document_text = (
        "<line idx='0'>First line</line>\n"
        "<line idx='1'>Second line</line>\n"
        "<line idx='2'>Third line</line>\n"
    )
    ctx = MockContext(document_text)
    response_obj = MockResponseObj(
        response_text="Here is the info.",
        citations=[
            MockCitation(citation_number=1, line_numbers=[0, 1]),
            MockCitation(citation_number=2, line_numbers=[2]),
        ],
    )
    agent._sllm = MockSLLM(response_obj)
    event = MockChatEvent(msg="Tell me about the text.")

    response_event = run_async(agent.chat(ctx, event))

    assert response_event.citations == {
        1: ["First line", "Second line"],
        2: ["Third line"],
    }


def test_chat_out_of_bounds_citations():
    agent = ParseAndChat()
    document_text = "<line idx='0'>Only line</line>\n"
    ctx = MockContext(document_text)
    response_obj = MockResponseObj(
        response_text="Info.",
        citations=[
            MockCitation(citation_number=1, line_numbers=[0]),
            MockCitation(citation_number=2, line_numbers=[1]),  # Out of bounds upper
            MockCitation(citation_number=3, line_numbers=[-1]),  # Out of bounds lower
        ],
    )
    agent._sllm = MockSLLM(response_obj)
    event = MockChatEvent(msg="Tell me about the text.")

    response_event = run_async(agent.chat(ctx, event))

    assert response_event.citations == {1: ["Only line"]}


def test_chat_empty_document():
    agent = ParseAndChat()
    document_text = ""
    ctx = MockContext(document_text)
    response_obj = MockResponseObj(
        response_text="Info.",
        citations=[
            MockCitation(citation_number=1, line_numbers=[0]),
        ],
    )
    agent._sllm = MockSLLM(response_obj)
    event = MockChatEvent(msg="Tell me about the text.")

    response_event = run_async(agent.chat(ctx, event))

    assert response_event.citations == {}


def test_chat_duplicate_citations():
    agent = ParseAndChat()
    document_text = "<line idx='0'>Line</line>\n"
    ctx = MockContext(document_text)
    response_obj = MockResponseObj(
        response_text="Info.",
        citations=[
            MockCitation(citation_number=1, line_numbers=[0, 0]),
        ],
    )
    agent._sllm = MockSLLM(response_obj)
    event = MockChatEvent(msg="Tell me about the text.")

    response_event = run_async(agent.chat(ctx, event))

    assert response_event.citations == {1: ["Line", "Line"]}


def test_chat_no_citations():
    agent = ParseAndChat()
    document_text = "<line idx='0'>Line</line>\n"
    ctx = MockContext(document_text)
    response_obj = MockResponseObj(response_text="Info.", citations=[])
    agent._sllm = MockSLLM(response_obj)
    event = MockChatEvent(msg="Tell me about the text.")

    response_event = run_async(agent.chat(ctx, event))

    assert response_event.citations == {}
