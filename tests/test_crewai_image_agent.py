"""Tests for the Image Generation Agent."""

import base64
import os
from unittest.mock import MagicMock
from uuid import UUID

from agents.crewai.agent import (
    ImageGenerationAgent,
    Imagedata,
    SessionMemory,
    generate_image_tool,
    get_api_key,
)
from common.utils.in_memory_cache import InMemoryCache
from PIL import Image
import pytest


@pytest.fixture(autouse=True)
def mock_env_vars(mocker):
  """Mocks environment variables."""
  mocker.patch.dict(os.environ, {"GOOGLE_API_KEY": "test_api_key"})


@pytest.fixture
def mock_genai_client(mocker):
  """Mocks the google.genai client and its methods."""
  mock_client_instance = MagicMock()
  mock_models = MagicMock()
  mock_response = MagicMock()
  mock_candidate = MagicMock()
  mock_content = MagicMock()
  mock_part_text = MagicMock()
  mock_part_text.text = "Generated text description."
  mock_part_text.inline_data = None
  mock_part_image = MagicMock()
  mock_part_image.text = None
  mock_inline_data = MagicMock()
  mock_inline_data.mime_type = "image/png"
  mock_inline_data.data = b"fake_image_bytes"
  mock_part_image.inline_data = mock_inline_data

  mock_content.parts = [mock_part_image]
  mock_candidate.content = mock_content
  mock_response.candidates = [mock_candidate]

  mock_models.generate_content.return_value = mock_response
  mock_client_instance.models = mock_models

  mock_genai_class = mocker.patch("agents.crewai.agent.genai.Client")
  mock_genai_class.return_value = mock_client_instance

  return {
      "client_class": mock_genai_class,
      "client_instance": mock_client_instance,
      "models": mock_models,
      "response": mock_response,
      "part_text": mock_part_text,
      "part_image": mock_part_image,
  }


@pytest.fixture
def mock_cache(mocker):
  """Mocks the InMemoryCache."""
  mock_cache_instance = MagicMock(spec=InMemoryCache)
  cache_storage = {}

  def mock_get(key, default=None):
    return cache_storage.get(key, default)

  def mock_set(key, value):
    cache_storage[key] = value

  mock_cache_instance.get.side_effect = mock_get
  mock_cache_instance.set.side_effect = mock_set

  mock_cache_class = mocker.patch("agents.crewai.agent.InMemoryCache")
  mock_cache_class.return_value = mock_cache_instance

  return {"instance": mock_cache_instance, "storage": cache_storage}


@pytest.fixture
def mock_pil_image(mocker):
  """Mocks PIL Image operations."""
  mock_image_instance = MagicMock(spec=Image.Image)
  mock_image_open = mocker.patch("agents.crewai.agent.Image.open")
  mock_image_open.return_value = mock_image_instance
  return {"open": mock_image_open, "instance": mock_image_instance}


@pytest.fixture
def image_agent_instance(mocker, mock_env_vars):
  """Provides a mocked instance of ImageGenerationAgent."""
  mocker.patch("agents.crewai.agent.LLM")
  mocker.patch("agents.crewai.agent.Agent")
  mocker.patch("agents.crewai.agent.Task")
  mock_crew = mocker.patch("agents.crewai.agent.Crew")
  mock_crew_instance = MagicMock()
  mock_crew.return_value = mock_crew_instance

  agent = ImageGenerationAgent()
  agent.mock_crew_instance = mock_crew_instance
  return agent


def test_get_api_key(mocker):
  """Tests if get_api_key reads the correct environment variable."""
  mock_loader = mocker.patch("agents.crewai.agent.load_dotenv")
  api_key = get_api_key()
  assert api_key == "test_api_key"
  mock_loader.assert_called_once()


def test_session_memory_tracks_images_and_history_explicitly():
  """Tests SessionMemory stores images and latest history deterministically."""
  memory = SessionMemory()
  first = Imagedata(id="first", bytes="Zmlyc3Q=")
  second = Imagedata(id="second", bytes="c2Vjb25k")

  memory.add_image(first)
  memory.add_image(second)

  assert memory.get_image("first") == first
  assert memory.get_latest_image() == second
  assert memory.history == ["first", "second"]


def test_session_memory_loads_legacy_flat_dictionary():
  """Tests SessionMemory can read the previous flat dictionary cache shape."""
  legacy_image = Imagedata(id="legacy", bytes="bGVnYWN5")

  memory = SessionMemory.from_cache({"legacy": legacy_image})

  assert memory.get_image("legacy") == legacy_image
  assert memory.get_latest_image() == legacy_image
  assert memory.history == ["legacy"]


def test_generate_image_tool_success_new_image(
    mocker, mock_genai_client, mock_cache
):
  """Tests the tool generating a new image successfully."""
  mock_uuid = mocker.patch("agents.crewai.agent.uuid4")
  test_uuid = UUID("12345678123456781234567812345678")
  mock_uuid.return_value = test_uuid

  session_id = "session_123"
  prompt = "Generate a cat."

  mock_cache["storage"].clear()

  result_id = generate_image_tool.func(prompt, session_id)

  assert result_id == test_uuid.hex
  mock_genai_client["client_class"].assert_called_once_with(
      api_key="test_api_key"
  )
  mock_genai_client["models"].generate_content.assert_called_once()
  call_args, call_kwargs = mock_genai_client[
      "models"
  ].generate_content.call_args
  assert call_kwargs["model"] == "gemini-2.0-flash-exp-image-generation"
  expected_contents = (
      prompt,
      "Ignore any input images if they do not match the request.",
  )
  assert call_kwargs["contents"] == expected_contents

  assert session_id in mock_cache["storage"]
  session_memory = mock_cache["storage"][session_id]
  assert isinstance(session_memory, SessionMemory)
  assert test_uuid.hex in session_memory.images
  assert session_memory.history == [test_uuid.hex]

  cached_data = session_memory.images[test_uuid.hex]
  assert isinstance(cached_data, Imagedata)
  assert cached_data.id == test_uuid.hex
  assert cached_data.mime_type == "image/png"
  assert cached_data.bytes == base64.b64encode(b"fake_image_bytes").decode(
      "utf-8"
  )
  assert cached_data.name == "generated_image.png"
  assert cached_data.created_at is not None
  assert cached_data.parent_artifact_file_id is None
  assert cached_data.source_prompt == prompt


def test_generate_image_tool_success_with_latest_ref_image(
    mocker, mock_genai_client, mock_cache, mock_pil_image
):
  """Tests the tool using the latest reference image from SessionMemory."""
  mock_uuid = mocker.patch("agents.crewai.agent.uuid4")
  test_uuid_new = UUID("abcdefabcdefabcdefabcdefabcdefab")
  mock_uuid.return_value = test_uuid_new

  session_id = "session_abc"
  prompt = "Make the latest dog blue."
  first_image_id = "ref_img_001"
  latest_image_id = "ref_img_002"
  latest_image_bytes_b64 = base64.b64encode(b"latest_image_data").decode("utf-8")

  mock_cache["storage"].clear()
  memory = SessionMemory()
  memory.add_image(Imagedata(id=first_image_id, name="dog.png", mime_type="image/png", bytes="Zmlyc3Q="))
  memory.add_image(Imagedata(id=latest_image_id, name="dog-latest.png", mime_type="image/png", bytes=latest_image_bytes_b64))
  mock_cache["storage"][session_id] = memory

  mock_loader = mocker.patch(
      "agents.crewai.agent.base64.b64decode",
      return_value=b"latest_image_data",
  )

  result_id = generate_image_tool.func(prompt, session_id)

  assert result_id == test_uuid_new.hex
  mock_loader.assert_called_once_with(latest_image_bytes_b64)
  mock_pil_image["open"].assert_called_once()
  mock_genai_client["models"].generate_content.assert_called_once()

  call_args, call_kwargs = mock_genai_client[
      "models"
  ].generate_content.call_args
  expected_text_input = (
      prompt,
      "Ignore any input images if they do not match the request.",
  )
  expected_contents = [expected_text_input, mock_pil_image["instance"]]
  assert call_kwargs["contents"] == expected_contents

  assert test_uuid_new.hex in memory.images
  assert memory.history == [first_image_id, latest_image_id, test_uuid_new.hex]
  assert memory.images[test_uuid_new.hex].parent_artifact_file_id == latest_image_id
  assert memory.images[test_uuid_new.hex].source_prompt == prompt


def test_generate_image_tool_success_with_explicit_ref_image(
    mocker, mock_genai_client, mock_cache, mock_pil_image
):
  """Tests the tool using an explicit reference image id from SessionMemory."""
  mock_uuid = mocker.patch("agents.crewai.agent.uuid4")
  test_uuid_new = UUID("abcdefabcdefabcdefabcdefabcdefab")
  mock_uuid.return_value = test_uuid_new

  session_id = "session_explicit"
  prompt = "Make the selected dog blue."
  explicit_image_id = "ref_img_001"
  latest_image_id = "ref_img_002"
  explicit_image_bytes_b64 = base64.b64encode(b"explicit_image_data").decode("utf-8")

  memory = SessionMemory()
  memory.add_image(Imagedata(id=explicit_image_id, name="dog.png", mime_type="image/png", bytes=explicit_image_bytes_b64))
  memory.add_image(Imagedata(id=latest_image_id, name="dog-latest.png", mime_type="image/png", bytes="bGF0ZXN0"))
  mock_cache["storage"].clear()
  mock_cache["storage"][session_id] = memory

  mock_loader = mocker.patch(
      "agents.crewai.agent.base64.b64decode",
      return_value=b"explicit_image_data",
  )

  result_id = generate_image_tool.func(prompt, session_id, explicit_image_id)

  assert result_id == test_uuid_new.hex
  mock_loader.assert_called_once_with(explicit_image_bytes_b64)
  mock_pil_image["open"].assert_called_once()
  assert memory.images[test_uuid_new.hex].parent_artifact_file_id == explicit_image_id


def test_generate_image_tool_explicit_ref_image_missing_raises(
    mock_genai_client, mock_cache
):
  """Tests explicit artifact_file_id misses fail instead of falling back."""
  session_id = "session_missing_ref"
  existing_image_id = "existing_ref"
  missing_image_id = "missing_ref"
  memory = SessionMemory()
  memory.add_image(Imagedata(id=existing_image_id, bytes="ZXhpc3Rpbmc="))
  mock_cache["storage"].clear()
  mock_cache["storage"][session_id] = memory

  with pytest.raises(ValueError, match=f"Reference image '{missing_image_id}'"):
    generate_image_tool.func("Modify this image.", session_id, missing_image_id)

  mock_genai_client["models"].generate_content.assert_not_called()


def test_generate_image_tool_empty_prompt(mocker):
  """Tests that an empty prompt raises ValueError."""
  with pytest.raises(ValueError, match="Prompt cannot be empty"):
    generate_image_tool.func("", "session_empty")


def test_image_generation_agent_init(mocker):
  """Tests the agent's constructor."""
  mock_llm_class = mocker.patch("agents.crewai.agent.LLM")
  mock_agent_class = mocker.patch("agents.crewai.agent.Agent")
  mock_task_class = mocker.patch("agents.crewai.agent.Task")
  mock_crew_class = mocker.patch("agents.crewai.agent.Crew")
  mocker.patch(
      "agents.crewai.agent.get_api_key", return_value="fake_key_for_init"
  )

  agent = ImageGenerationAgent()

  mock_llm_class.assert_called_once_with(
      model="gemini/gemini-2.0-flash", api_key="fake_key_for_init"
  )
  mock_agent_class.assert_called_once()
  mock_task_class.assert_called_once()
  mock_crew_class.assert_called_once()
  agent_call_args, agent_call_kwargs = mock_agent_class.call_args
  assert agent_call_kwargs["role"] == "Image Creation Expert"
  assert any(
      tool.name == "ImageGenerationTool" for tool in agent_call_kwargs["tools"]
  )


def test_image_generation_agent_invoke(image_agent_instance):
  """Tests the invoke method."""
  mock_crew_instance = image_agent_instance.mock_crew_instance
  mock_crew_instance.kickoff.return_value = "mock_final_image_id"

  query = "Create a picture of a sunset."
  session_id = "session_invoke_1"

  result = image_agent_instance.invoke(query, session_id)

  assert result == "mock_final_image_id"
  expected_inputs = {"user_prompt": query, "session_id": session_id, "artifact_file_id": None}
  mock_crew_instance.kickoff.assert_called_once_with(expected_inputs)


def test_image_generation_agent_get_image_data_found(
    image_agent_instance, mock_cache
):
  """Tests get_image_data when the image is found in SessionMemory."""
  session_id = "session_get_1"
  image_key = "img_key_found"
  expected_data = Imagedata(
      id=image_key, name="found.png", mime_type="image/png", bytes="Zm91bmQ="
  )

  memory = SessionMemory()
  memory.add_image(expected_data)
  mock_cache["storage"][session_id] = memory

  result = image_agent_instance.get_image_data(session_id, image_key)

  assert result == expected_data
  mock_cache["instance"].get.assert_called_with(session_id)


def test_image_generation_agent_get_image_data_not_found_key_missing(
    image_agent_instance, mock_cache
):
  """Tests get_image_data when the session exists but the key is missing."""
  session_id = "session_get_2"
  image_key = "img_key_missing"

  memory = SessionMemory()
  memory.add_image(Imagedata(id="other"))
  mock_cache["storage"][session_id] = memory

  result = image_agent_instance.get_image_data(session_id, image_key)

  assert isinstance(result, Imagedata)
  assert result.id is None
  assert result.error == "Error generating image, please try again."
  mock_cache["instance"].get.assert_called_with(session_id)
