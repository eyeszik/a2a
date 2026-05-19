import unittest
import json
from pydantic import ValidationError
from service.types import Event, FunctionCall
from common.types import Message, TextPart
from state.host_agent_service import convert_event_to_state
from state.state import StateEvent

class EventTypesTest(unittest.TestCase):

    def test_function_call_validation(self):
        # Validates with name and optional args
        fc = FunctionCall(name="get_weather", args={"location": "London"})
        self.assertEqual(fc.name, "get_weather")
        self.assertEqual(fc.args, {"location": "London"})
        self.assertEqual(fc.type, "function_call")

        # args defaults to {}
        fc_no_args = FunctionCall(name="get_time")
        self.assertEqual(fc_no_args.args, {})

        # missing name fails validation
        with self.assertRaises(ValidationError):
            FunctionCall(args={"a": 1})

    def test_event_content_accepts_message(self):
        msg = Message(role="user", parts=[TextPart(text="hello")])
        event = Event(id="1", actor="user", content=msg, timestamp=1.0)
        self.assertIsInstance(event.content, Message)

    def test_event_content_accepts_function_call(self):
        fc = FunctionCall(name="test_func")
        event = Event(id="2", actor="agent", content=fc, timestamp=2.0)
        self.assertIsInstance(event.content, FunctionCall)
        self.assertEqual(event.content.name, "test_func")

    def test_event_content_accepts_dict(self):
        legacy_dict = {"some": "data", "conversation_id": "conv-123"}
        event = Event(id="3", actor="system", content=legacy_dict, timestamp=3.0)
        self.assertIsInstance(event.content, dict)
        self.assertEqual(event.content["some"], "data")

    def test_convert_event_to_state_function_call(self):
        fc = FunctionCall(name="fetch_data", args={"query": "test"})
        event = Event(id="ev-4", actor="bot", content=fc, timestamp=4.0)
        state_event = convert_event_to_state(event)

        self.assertIsInstance(state_event, StateEvent)
        self.assertEqual(state_event.actor, "bot")
        self.assertEqual(state_event.role, "system")

        # Verify it serialized to JSON string
        self.assertEqual(len(state_event.content), 1)
        content_str, mime = state_event.content[0]
        self.assertEqual(mime, "application/json")

        parsed = json.loads(content_str)
        self.assertEqual(parsed["name"], "fetch_data")
        self.assertEqual(parsed["args"], {"query": "test"})

    def test_convert_event_to_state_legacy_dict(self):
        legacy_dict = {"conversation_id": "c-5", "status": "ok"}
        event = Event(id="ev-5", actor="sys", content=legacy_dict, timestamp=5.0)
        state_event = convert_event_to_state(event)

        self.assertEqual(state_event.conversation_id, "c-5")
        self.assertEqual(state_event.actor, "sys")
        self.assertEqual(state_event.role, "system")

        content_str, mime = state_event.content[0]
        self.assertEqual(mime, "application/json")
        self.assertIn("'status': 'ok'", content_str)

    def test_convert_event_to_state_message(self):
        msg = Message(role="user", parts=[TextPart(text="hello")], metadata={"conversation_id": "c-6"})
        event = Event(id="ev-6", actor="user1", content=msg, timestamp=6.0)
        state_event = convert_event_to_state(event)

        self.assertEqual(state_event.conversation_id, "c-6")
        self.assertEqual(state_event.actor, "user1")
        self.assertEqual(state_event.role, "user")

        content_str, mime = state_event.content[0]
        self.assertEqual(mime, "text/plain")
        self.assertEqual(content_str, "hello")

if __name__ == "__main__":
    unittest.main()
