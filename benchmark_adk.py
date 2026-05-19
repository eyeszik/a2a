import time
import uuid
import sys
from unittest.mock import MagicMock

# Define Mock Classes
class MockBaseModel:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
    def model_dump(self):
        return self.__dict__

# Create Mock Modules
mock_pydantic = MagicMock()
mock_pydantic.BaseModel = MockBaseModel
sys.modules["pydantic"] = mock_pydantic

mock_common_types = MagicMock()
mock_common_types.Task = type("Task", (MockBaseModel,), {})
mock_common_types.TaskStatus = type("TaskStatus", (MockBaseModel,), {})
mock_common_types.TaskState = type("TaskState", (object,), {"SUBMITTED": "SUBMITTED"})
sys.modules["common.types"] = mock_common_types

mock_service_types = MagicMock()
mock_service_types.Conversation = type("Conversation", (MockBaseModel,), {})
mock_service_types.Event = type("Event", (MockBaseModel,), {})
sys.modules["service.types"] = mock_service_types

# Other dependencies
m = MagicMock()
sys.modules["fastapi"] = m
sys.modules["uvicorn"] = m
sys.modules["mesop"] = m
sys.modules["google"] = m
sys.modules["google.adk"] = m
sys.modules["google.adk.sessions.in_memory_session_service"] = m
sys.modules["google.adk.memory.in_memory_memory_service"] = m
sys.modules["google.adk.artifacts"] = m
sys.modules["google.adk.events.event"] = m
sys.modules["google.adk.events.event_actions"] = m
sys.modules["google.genai"] = m
sys.modules["google.genai.types"] = m
sys.modules["utils.agent_card"] = MagicMock()
sys.modules["hosts.multiagent.host_agent"] = MagicMock()
sys.modules["service.server.test_image"] = MagicMock()
sys.modules["httpx"] = MagicMock()
sys.modules["hosts.multiagent.remote_agent_connection"] = MagicMock()

from service.server.adk_host_manager import ADKHostManager

def benchmark():
    manager = ADKHostManager()
    num_tasks = 2000
    tasks = []
    for i in range(num_tasks):
        t = mock_common_types.Task(id=str(uuid.uuid4()))
        tasks.append(t)
        manager.add_task(t)

    start_time = time.time()
    for t in tasks:
        manager.update_task(t)
    end_time = time.time()

    print(f"BASELINE_TIME: {end_time - start_time:.4f} seconds")

if __name__ == "__main__":
    benchmark()
