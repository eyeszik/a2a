import unittest
from typing import List, Tuple

from common.types import Message, Task, AgentCard
from service.types import Conversation, Event
from service.server.application_manager import ApplicationManager


class MockApplicationManager(ApplicationManager):
    def __init__(self):
        self._conversations: List[Conversation] = []
        self._tasks: List[Task] = []
        self._agents: List[AgentCard] = []
        self._events: List[Event] = []
        self._pending_messages: List[str] = []

    def create_conversation(self) -> Conversation:
        conv = Conversation(conversation_id="test-conv", is_active=True)
        self._conversations.append(conv)
        return conv

    def sanitize_message(self, message: Message) -> Message:
        if not message.metadata:
            message.metadata = {}
        message.metadata["sanitized"] = True
        return message

    async def process_message(self, message: Message):
        self._events.append(
            Event(id="test-event", actor="test", content=message, timestamp=0.0)
        )

    def register_agent(self, url: str):
        card = AgentCard(
            name="test-agent",
            url=url,
            description="test agent",
            modalities=["text"],
            instructions="",
        )
        self._agents.append(card)

    def get_pending_messages(self) -> List[Tuple[str, str]]:
        return self._pending_messages

    @property
    def conversations(self) -> List[Conversation]:
        return self._conversations

    @property
    def tasks(self) -> List[Task]:
        return self._tasks

    @property
    def agents(self) -> List[AgentCard]:
        return self._agents

    @property
    def events(self) -> List[Event]:
        return self._events


class ApplicationManagerTest(unittest.TestCase):
    def test_instantiation(self):
        """Test that we can instantiate a concrete subclass of ApplicationManager."""
        manager = MockApplicationManager()
        self.assertIsInstance(manager, ApplicationManager)

    def test_abstract_methods_exist(self):
        """Verify that the ApplicationManager has the expected abstract methods and properties."""
        abstract_methods = ApplicationManager.__abstractmethods__
        expected_methods = {
            "create_conversation",
            "sanitize_message",
            "process_message",
            "register_agent",
            "get_pending_messages",
            "conversations",
            "tasks",
            "agents",
            "events",
        }
        self.assertEqual(abstract_methods, expected_methods)

    def test_incomplete_implementation(self):
        """Verify that a class missing an abstract method cannot be instantiated."""

        class IncompleteManager(ApplicationManager):
            def create_conversation(self):
                pass

            # Missing other abstract methods

        with self.assertRaises(TypeError):
            IncompleteManager()


if __name__ == "__main__":
    unittest.main()


class AbstractMethodTest(unittest.TestCase):
    def test_cant_instantiate_abstract(self):
        """Verify that ApplicationManager can't be instantiated directly."""
        with self.assertRaises(TypeError):
            ApplicationManager()
