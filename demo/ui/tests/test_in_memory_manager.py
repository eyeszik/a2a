import unittest
import asyncio

from common.types import Message, Task, TextPart, TaskStatus, TaskState, AgentCard
from service.types import Event
from service.server.in_memory_manager import InMemoryFakeAgentManager


class InMemoryManagerTest(unittest.TestCase):
    def setUp(self):
        self.manager = InMemoryFakeAgentManager()

    def test_instantiation(self):
        """Test instantiation of InMemoryFakeAgentManager."""
        self.assertIsInstance(self.manager, InMemoryFakeAgentManager)

    def test_create_conversation(self):
        """Test create_conversation method."""
        conv = self.manager.create_conversation()
        self.assertIsNotNone(conv)
        self.assertTrue(conv.is_active)
        self.assertIsNotNone(conv.conversation_id)
        self.assertEqual(len(self.manager.conversations), 1)
        self.assertEqual(
            self.manager.conversations[0].conversation_id, conv.conversation_id
        )

    def test_sanitize_message(self):
        """Test sanitize_message method adds metadata and message_id."""
        msg = Message(role="user", parts=[TextPart(text="Hello")])
        sanitized_msg = self.manager.sanitize_message(msg)
        self.assertIsNotNone(sanitized_msg.metadata)
        self.assertIn("message_id", sanitized_msg.metadata)
        self.assertIsNotNone(sanitized_msg.metadata["message_id"])

    def test_get_conversation(self):
        """Test get_conversation method retrieves the correct conversation."""
        conv1 = self.manager.create_conversation()
        conv2 = self.manager.create_conversation()

        retrieved_conv1 = self.manager.get_conversation(conv1.conversation_id)
        self.assertEqual(retrieved_conv1, conv1)

        retrieved_conv2 = self.manager.get_conversation(conv2.conversation_id)
        self.assertEqual(retrieved_conv2, conv2)

        retrieved_none = self.manager.get_conversation("non_existent_id")
        self.assertIsNone(retrieved_none)

    def test_get_conversation_none(self):
        """Test get_conversation with None ID."""
        self.assertIsNone(self.manager.get_conversation(None))

    def test_process_message_sync(self):
        """Test process_message method sets up event and handles basic sync reply (when next_message_idx == 0)."""
        conv = self.manager.create_conversation()
        msg = Message(
            role="user",
            parts=[TextPart(text="Hello")],
            metadata={"conversation_id": conv.conversation_id},
        )
        msg = self.manager.sanitize_message(msg)

        # When _next_message_idx is 0, process_message handles without adding to task map initially
        self.manager._next_message_idx = 0
        asyncio.run(self.manager.process_message(msg))

        # Verify event was added for incoming message
        self.assertEqual(len(self.manager.events), 2)
        self.assertEqual(self.manager.events[0].content, msg)
        self.assertEqual(self.manager.events[0].actor, "host")

        # Verify conversation updated
        self.assertEqual(len(conv.messages), 2)
        self.assertEqual(conv.messages[0], msg)

        # Verify pending message id removed
        self.assertNotIn(msg.metadata["message_id"], self.manager._pending_message_ids)

    def test_process_message_async(self):
        """Test process_message method sets up event and handles async reply (when next_message_idx != 0)."""
        conv = self.manager.create_conversation()
        msg = Message(
            role="user",
            parts=[TextPart(text="Hello")],
            metadata={"conversation_id": conv.conversation_id},
        )
        msg = self.manager.sanitize_message(msg)

        self.manager._next_message_idx = 1
        asyncio.run(self.manager.process_message(msg))

        self.assertEqual(len(self.manager.events), 2)
        self.assertEqual(self.manager.events[0].content, msg)

        self.assertEqual(len(conv.messages), 2)
        self.assertEqual(conv.messages[0], msg)

        self.assertNotIn(msg.metadata["message_id"], self.manager._pending_message_ids)

        # Ensure task was created
        self.assertEqual(len(self.manager.tasks), 1)

    def test_get_pending_messages(self):
        """Test get_pending_messages returns the expected statuses."""
        # Setup basic
        conv = self.manager.create_conversation()
        msg = Message(
            role="user",
            parts=[TextPart(text="Hello")],
            metadata={"conversation_id": conv.conversation_id},
        )
        msg = self.manager.sanitize_message(msg)

        # If message not in task map
        self.manager._pending_message_ids.append(msg.metadata["message_id"])
        pending = self.manager.get_pending_messages()
        self.assertEqual(pending, [(msg.metadata["message_id"], "")])

        # If message in task map but no task
        self.manager._task_map[msg.metadata["message_id"]] = "task1"
        pending = self.manager.get_pending_messages()
        self.assertEqual(pending, [(msg.metadata["message_id"], "")])

        # If message in task map, task exists, but only 1 history item
        task_status = TaskStatus(state=TaskState.WORKING)
        task = Task(
            id="task1",
            sessionId=conv.conversation_id,
            status=task_status,
            history=[msg],
        )
        self.manager.add_task(task)
        pending = self.manager.get_pending_messages()
        self.assertEqual(pending, [(msg.metadata["message_id"], "Working...")])

        # If message in task map, task exists, history > 1, text part
        msg2 = Message(role="agent", parts=[TextPart(text="Response part")])
        task.history.append(msg2)
        pending = self.manager.get_pending_messages()
        self.assertEqual(pending, [(msg.metadata["message_id"], "Response part")])



    def test_state_isolation(self):
        """Test that state is isolated between instances."""
        manager1 = InMemoryFakeAgentManager()
        manager2 = InMemoryFakeAgentManager()

        manager1.create_conversation()
        self.assertEqual(len(manager1.conversations), 1)
        self.assertEqual(len(manager2.conversations), 0)

    def test_get_conversation_invalid_id(self):
        """Test get_conversation handles invalid IDs."""
        self.assertIsNone(self.manager.get_conversation("invalid-id"))
        self.assertIsNone(self.manager.get_conversation(""))
        self.assertIsNone(self.manager.get_conversation(None))

    from unittest.mock import patch

    @patch('service.server.in_memory_manager.get_agent_card')
    def test_register_agent(self, mock_get_agent_card):
        """Test agent registration and retrieval."""
        self.assertEqual(len(self.manager.agents), 0)
        # Using a valid enough URL/name for get_agent_card (it handles exceptions by returning default card in utils)
        mock_get_agent_card.return_value = AgentCard(name="agent", url="http://example.com/agent", description="", modalities=[], instructions="", version="1.0", capabilities={}, skills=[])
        self.manager.register_agent("http://example.com/agent")
        self.assertEqual(len(self.manager.agents), 1)
        self.assertEqual(self.manager.agents[0].url, "http://example.com/agent")

    def test_sanitize_message_edge_cases(self):
        """Test sanitize_message with different inputs."""
        # Message with no metadata
        msg1 = Message(role="user", parts=[TextPart(text="Test")])
        sanitized1 = self.manager.sanitize_message(msg1)
        self.assertIn("message_id", sanitized1.metadata)

        # Message with existing metadata
        msg2 = Message(
            role="user", parts=[TextPart(text="Test")], metadata={"existing": "val"}
        )
        sanitized2 = self.manager.sanitize_message(msg2)
        self.assertEqual(sanitized2.metadata["existing"], "val")
        self.assertIn("message_id", sanitized2.metadata)

    def test_task_operations(self):
        """Test adding and updating tasks."""
        task1 = Task(
            id="task1", status=TaskStatus(state=TaskState.SUBMITTED), history=[]
        )

        # Add task
        self.manager.add_task(task1)
        self.assertEqual(len(self.manager.tasks), 1)
        self.assertEqual(self.manager.tasks[0].id, "task1")

        # Update task
        task1.status.state = TaskState.WORKING
        self.manager.update_task(task1)
        self.assertEqual(self.manager.tasks[0].status.state, TaskState.WORKING)

    def test_add_event(self):
        """Test add_event explicitly adds to events."""
        event = Event(id="e1", actor="host", timestamp=0.0, content=Message(role="agent", parts=[]))
        self.manager.add_event(event)
        self.assertEqual(len(self.manager.events), 1)
        self.assertEqual(self.manager.events[0].id, "e1")

    def test_next_message_rotation(self):
        """Test next_message cycles correctly."""
        from service.server.in_memory_manager import _message_queue

        # Initial is 0
        self.assertEqual(self.manager._next_message_idx, 0)

        # Get first
        msg1 = self.manager.next_message()
        self.assertEqual(msg1, _message_queue[0])
        self.assertEqual(self.manager._next_message_idx, 1 % len(_message_queue))

        # Move to end
        self.manager._next_message_idx = len(_message_queue) - 1
        msg_last = self.manager.next_message()
        self.assertEqual(msg_last, _message_queue[-1])

        # Check wrapped
        self.assertEqual(self.manager._next_message_idx, 0)

if __name__ == "__main__":
    unittest.main()
