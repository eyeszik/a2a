import unittest
from unittest.mock import patch, MagicMock, AsyncMock
import httpx
import json

from service.client.client import ConversationClient
from service.types import (
    AgentClientHTTPError,
    AgentClientJSONError,
    CreateConversationRequest,
    CreateConversationResponse,
    ListConversationRequest,
    ListConversationResponse,
    SendMessageRequest,
    SendMessageResponse,
    ListMessageRequest,
    ListMessageResponse,
    GetEventRequest,
    GetEventResponse,
    PendingMessageRequest,
    PendingMessageResponse,
    ListTaskRequest,
    ListTaskResponse,
    RegisterAgentRequest,
    RegisterAgentResponse,
    ListAgentRequest,
    ListAgentResponse,
    Message,
)
from common.types import TextPart


class TestConversationClient(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.base_url = "http://testserver"
        self.client = ConversationClient(self.base_url + "/")

    def test_init_strips_trailing_slash(self):
        client = ConversationClient("http://localhost:12000/")
        self.assertEqual(client.base_url, "http://localhost:12000")

        client2 = ConversationClient("http://localhost:12000")
        self.assertEqual(client2.base_url, "http://localhost:12000")

    @patch("service.client.client.httpx.AsyncClient")
    async def test_send_request_success(self, mock_async_client_class):
        # Setup mock client
        mock_client = AsyncMock()
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "result": [{"conversation_id": "123", "is_active": True}]
        }
        mock_client.post.return_value = mock_response

        request = ListConversationRequest()

        result = await self.client._send_request(request)

        # Assertions
        self.assertEqual(
            result, {"result": [{"conversation_id": "123", "is_active": True}]}
        )
        mock_client.post.assert_called_once_with(
            f"{self.base_url}/conversation/list", json=request.model_dump()
        )
        mock_response.raise_for_status.assert_called_once()

    @patch("service.client.client.httpx.AsyncClient")
    async def test_send_request_http_error(self, mock_async_client_class):
        mock_client = AsyncMock()
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        mock_response = MagicMock()
        mock_response.status_code = 404
        # httpx.HTTPStatusError requires request and response kwargs
        mock_request = MagicMock()
        mock_client.post.return_value = mock_response

        # We need to make raise_for_status actually raise the error
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Not Found", request=mock_request, response=mock_response
        )

        request = ListConversationRequest()

        with self.assertRaisesRegex(
            AgentClientHTTPError, "HTTP Error 404: Not Found"
        ) as cm:
            await self.client._send_request(request)

        self.assertEqual(cm.exception.status_code, 404)

    @patch("service.client.client.httpx.AsyncClient")
    async def test_send_request_json_error(self, mock_async_client_class):
        mock_client = AsyncMock()
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        mock_response = MagicMock()
        mock_client.post.return_value = mock_response

        # Simulate JSONDecodeError
        mock_response.json.side_effect = json.JSONDecodeError("Expecting value", "", 0)

        request = ListConversationRequest()

        with self.assertRaisesRegex(
            AgentClientJSONError,
            "JSON Error: Expecting value: line 1 column 1 \\(char 0\\)",
        ):
            await self.client._send_request(request)

    @patch.object(ConversationClient, "_send_request")
    async def test_send_message(self, mock_send_request):
        mock_send_request.return_value = {
            "jsonrpc": "2.0",
            "result": {"message_id": "msg123", "conversation_id": "conv123"},
        }

        msg = Message(role="user", parts=[TextPart(text="hello")])
        request = SendMessageRequest(params=msg)

        response = await self.client.send_message(request)

        mock_send_request.assert_called_once_with(request)
        self.assertIsInstance(response, SendMessageResponse)
        self.assertEqual(response.result.message_id, "msg123")

    @patch.object(ConversationClient, "_send_request")
    async def test_create_conversation(self, mock_send_request):
        mock_send_request.return_value = {
            "jsonrpc": "2.0",
            "result": {
                "conversation_id": "conv1",
                "is_active": True,
                "name": "New Conv",
            },
        }

        request = CreateConversationRequest()

        response = await self.client.create_conversation(request)

        mock_send_request.assert_called_once_with(request)
        self.assertIsInstance(response, CreateConversationResponse)
        self.assertEqual(response.result.conversation_id, "conv1")

    @patch.object(ConversationClient, "_send_request")
    async def test_list_conversation(self, mock_send_request):
        mock_send_request.return_value = {
            "jsonrpc": "2.0",
            "result": [{"conversation_id": "conv1", "is_active": True}],
        }

        request = ListConversationRequest()

        response = await self.client.list_conversation(request)

        mock_send_request.assert_called_once_with(request)
        self.assertIsInstance(response, ListConversationResponse)
        self.assertEqual(len(response.result), 1)
        self.assertEqual(response.result[0].conversation_id, "conv1")

    @patch.object(ConversationClient, "_send_request")
    async def test_get_events(self, mock_send_request):
        mock_send_request.return_value = {
            "jsonrpc": "2.0",
            "result": [
                {
                    "id": "evt1",
                    "actor": "user",
                    "content": {"role": "user", "parts": []},
                    "timestamp": 123.0,
                }
            ],
        }

        request = GetEventRequest()

        response = await self.client.get_events(request)

        mock_send_request.assert_called_once_with(request)
        self.assertIsInstance(response, GetEventResponse)
        self.assertEqual(len(response.result), 1)

    @patch.object(ConversationClient, "_send_request")
    async def test_list_messages(self, mock_send_request):
        mock_send_request.return_value = {
            "jsonrpc": "2.0",
            "result": [{"role": "user", "parts": []}],
        }

        request = ListMessageRequest(params="conv1")

        response = await self.client.list_messages(request)

        mock_send_request.assert_called_once_with(request)
        self.assertIsInstance(response, ListMessageResponse)
        self.assertEqual(len(response.result), 1)

    @patch.object(ConversationClient, "_send_request")
    async def test_get_pending_messages(self, mock_send_request):
        mock_send_request.return_value = {
            "jsonrpc": "2.0",
            "result": [["conv1", "msg1"]],
        }

        request = PendingMessageRequest()

        response = await self.client.get_pending_messages(request)

        mock_send_request.assert_called_once_with(request)
        self.assertIsInstance(response, PendingMessageResponse)
        self.assertEqual(list(response.result[0]), ["conv1", "msg1"])

    @patch.object(ConversationClient, "_send_request")
    async def test_list_tasks(self, mock_send_request):
        mock_send_request.return_value = {
            "jsonrpc": "2.0",
            "result": [{"id": "task1", "status": {"state": "submitted"}}],
        }

        request = ListTaskRequest()

        response = await self.client.list_tasks(request)

        mock_send_request.assert_called_once_with(request)
        self.assertIsInstance(response, ListTaskResponse)
        self.assertEqual(len(response.result), 1)

    @patch.object(ConversationClient, "_send_request")
    async def test_register_agent(self, mock_send_request):
        mock_send_request.return_value = {"jsonrpc": "2.0", "result": "success"}

        request = RegisterAgentRequest(params="http://agent-url")

        response = await self.client.register_agent(request)

        mock_send_request.assert_called_once_with(request)
        self.assertIsInstance(response, RegisterAgentResponse)
        self.assertEqual(response.result, "success")

    @patch.object(ConversationClient, "_send_request")
    async def test_list_agents(self, mock_send_request):
        mock_send_request.return_value = {
            "jsonrpc": "2.0",
            "result": [
                {
                    "name": "agent1",
                    "url": "http://a",
                    "version": "1",
                    "capabilities": {
                        "streaming": False,
                        "pushNotifications": False,
                        "stateTransitionHistory": False,
                    },
                    "skills": [],
                }
            ],
        }

        request = ListAgentRequest()

        response = await self.client.list_agents(request)

        mock_send_request.assert_called_once_with(request)
        self.assertIsInstance(response, ListAgentResponse)
        self.assertEqual(len(response.result), 1)


if __name__ == "__main__":
    unittest.main()
