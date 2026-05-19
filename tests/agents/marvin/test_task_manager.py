from unittest.mock import MagicMock
import unittest

import sys

# We need to mock dependencies before importing AgentTaskManager
# However, we only mock what is strictly necessary to avoid import errors
# and to ensure tests are deterministic.

def setup_mocks():
    mock_pydantic = MagicMock()
    sys.modules["pydantic"] = mock_pydantic

    # Simple BaseModel that behaves like a dictionary/object
    class BaseModel:
        def __init__(self, **data):
            for k, v in data.items():
                setattr(self, k, v)
        def model_dump(self, **kwargs):
            return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}
        def model_copy(self, **kwargs):
            return self

    mock_pydantic.BaseModel = BaseModel
    mock_pydantic.Field = MagicMock()
    mock_pydantic.TypeAdapter = MagicMock()

    # Mock other external dependencies that might be triggered by imports
    sys.modules["marvin"] = MagicMock()
    sys.modules["starlette"] = MagicMock()
    sys.modules["starlette.applications"] = MagicMock()
    sys.modules["starlette.responses"] = MagicMock()
    sys.modules["starlette.routing"] = MagicMock()
    sys.modules["starlette.requests"] = MagicMock()
    sys.modules["starlette.middleware"] = MagicMock()
    sys.modules["starlette.middleware.cors"] = MagicMock()
    sys.modules["sse_starlette"] = MagicMock()
    sys.modules["sse_starlette.sse"] = MagicMock()
    sys.modules["httpx"] = MagicMock()
    sys.modules["jwcrypto"] = MagicMock()
    sys.modules["jwt"] = MagicMock()

setup_mocks()

from agents.marvin.task_manager import AgentTaskManager
from common.types import TaskState, DataPart, TextPart

class TestAgentTaskManager(unittest.TestCase):
    def setUp(self):
        self.mock_agent = MagicMock()
        self.mock_auth = MagicMock()
        self.task_manager = AgentTaskManager(self.mock_agent, self.mock_auth)

    def test_parse_agent_outcome_complete_with_data(self):
        agent_outcome = {
            "is_task_complete": True,
            "require_user_input": False,
            "text_parts": [TextPart(text="Task completed successfully")],
            "data": {"result": "42"}
        }

        status, artifacts = self.task_manager._parse_agent_outcome(agent_outcome)

        self.assertEqual(status.state, TaskState.COMPLETED)
        self.assertEqual(len(artifacts), 1)
        self.assertEqual(len(artifacts[0].parts), 2)
        self.assertIsInstance(artifacts[0].parts[0], TextPart)
        self.assertEqual(artifacts[0].parts[0].text, "Task completed successfully")
        self.assertIsInstance(artifacts[0].parts[1], DataPart)
        self.assertEqual(artifacts[0].parts[1].data, {"result": "42"})

    def test_parse_agent_outcome_complete_no_data(self):
        agent_outcome = {
            "is_task_complete": True,
            "require_user_input": False,
            "text_parts": [TextPart(text="Done")],
            "data": None
        }

        status, artifacts = self.task_manager._parse_agent_outcome(agent_outcome)

        self.assertEqual(status.state, TaskState.COMPLETED)
        self.assertEqual(len(artifacts), 1)
        self.assertEqual(len(artifacts[0].parts), 1)
        self.assertEqual(artifacts[0].parts[0].text, "Done")

    def test_parse_agent_outcome_input_required(self):
        agent_outcome = {
            "is_task_complete": False,
            "require_user_input": True,
            "text_parts": [TextPart(text="What is your name?")],
            "data": None
        }

        status, artifacts = self.task_manager._parse_agent_outcome(agent_outcome)

        self.assertEqual(status.state, TaskState.INPUT_REQUIRED)
        self.assertEqual(len(artifacts), 0)
        self.assertEqual(status.message.role, "agent")
        self.assertEqual(status.message.parts[0].text, "What is your name?")

    def test_parse_agent_outcome_working(self):
        # Case where is_task_complete is False and require_user_input is False
        agent_outcome = {
            "is_task_complete": False,
            "require_user_input": False,
            "text_parts": [TextPart(text="Processing...")],
            "data": {"partial": "data"}
        }

        status, artifacts = self.task_manager._parse_agent_outcome(agent_outcome)

        self.assertEqual(status.state, TaskState.WORKING)
        self.assertEqual(len(artifacts), 0)
        self.assertEqual(status.message.parts[0].text, "Processing...")
        self.assertIsInstance(status.message.parts[1], DataPart)
        self.assertEqual(status.message.parts[1].data, {"partial": "data"})

if __name__ == "__main__":
    unittest.main()
