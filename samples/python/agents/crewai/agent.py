"""Crew AI based sample for A2A protocol.

Handles the agents and also presents the tools required.
"""

import asyncio
import base64
from datetime import datetime, timezone
from io import BytesIO
import logging
import os
import re
from typing import Any, AsyncIterable, Dict
from uuid import uuid4

from common.utils.in_memory_cache import InMemoryCache
from crewai import Agent, Crew, LLM, Task
from crewai.process import Process
from crewai.tools import tool
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class Imagedata(BaseModel):
  """Represents image data and lineage metadata.

  Attributes:
    id: Unique identifier for the image.
    name: Name of the image.
    mime_type: MIME type of the image.
    bytes: Base64 encoded image data.
    error: Error message if there was an issue with the image.
    created_at: ISO-8601 UTC timestamp for when the image was cached.
    parent_artifact_file_id: Source image id used to generate this image.
    source_prompt: Prompt used to generate or modify the image.
  """

  id: str | None = None
  name: str | None = None
  mime_type: str | None = None
  bytes: str | None = None
  error: str | None = None
  created_at: str | None = None
  parent_artifact_file_id: str | None = None
  source_prompt: str | None = None


class SessionMemory(BaseModel):
  """Tracks image artifacts and explicit history for a single session."""

  images: dict[str, Imagedata] = Field(default_factory=dict)
  history: list[str] = Field(default_factory=list)

  @classmethod
  def from_cache(cls, cached_data: Any) -> "SessionMemory":
    """Build SessionMemory from current or legacy cache data."""
    if cached_data is None:
      return cls()

    if isinstance(cached_data, cls):
      return cached_data

    if isinstance(cached_data, dict):
      if "images" in cached_data:
        images = cached_data.get("images") or {}
        history = cached_data.get("history") or list(images.keys())
        return cls(images=images, history=history)

      memory = cls()
      for image_id, image_data in cached_data.items():
        if isinstance(image_data, Imagedata):
          memory.add_image(image_data, image_id=image_id)
      return memory

    logger.warning("Unsupported session cache payload type: %s", type(cached_data))
    return cls()

  def add_image(self, image_data: Imagedata, image_id: str | None = None) -> None:
    """Store image data and update explicit session history."""
    resolved_image_id = image_id or image_data.id
    if not resolved_image_id:
      raise ValueError("Image data must have an id before being cached")

    image_data.id = resolved_image_id
    self.images[resolved_image_id] = image_data
    if resolved_image_id in self.history:
      self.history.remove(resolved_image_id)
    self.history.append(resolved_image_id)

  def get_image(self, image_id: str) -> Imagedata | None:
    """Return an image by id."""
    return self.images.get(image_id)

  def get_latest_image(self) -> Imagedata | None:
    """Return the latest image based on explicit history, not dict order."""
    for image_id in reversed(self.history):
      image_data = self.images.get(image_id)
      if image_data is not None:
        return image_data
    return None


def get_api_key() -> str:
  """Helper method to handle API Key."""
  load_dotenv()
  return os.getenv("GOOGLE_API_KEY")


@tool("ImageGenerationTool")
def generate_image_tool(prompt: str, session_id: str, artifact_file_id: str = None) -> str:
  """Image generation tool that generates images or modifies a given image based on a prompt."""

  if not prompt:
    raise ValueError("Prompt cannot be empty")

  client = genai.Client(api_key=get_api_key())
  cache = InMemoryCache()

  text_input = (
      prompt,
      "Ignore any input images if they do not match the request.",
  )

  ref_image = None
  ref_image_data = None
  logger.info(f"Session id {session_id}")
  print(f"Session id {session_id}")

  session_memory = SessionMemory.from_cache(cache.get(session_id))

  if artifact_file_id:
    ref_image_data = session_memory.get_image(artifact_file_id)
    if ref_image_data is None:
      raise ValueError(
          f"Reference image '{artifact_file_id}' was not found for session '{session_id}'."
      )
    logger.info("Found reference image in prompt input")
  else:
    ref_image_data = session_memory.get_latest_image()

  if ref_image_data and ref_image_data.bytes:
    try:
      ref_bytes = base64.b64decode(ref_image_data.bytes)
      ref_image = Image.open(BytesIO(ref_bytes))
    except Exception as e:
      logger.error(f"Error loading reference image {e}")
      ref_image = None

  if ref_image:
    contents = [text_input, ref_image]
  else:
    contents = text_input

  try:
    response = client.models.generate_content(
        model="gemini-2.0-flash-exp-image-generation",
        contents=contents,
        config=types.GenerateContentConfig(response_modalities=["Text", "Image"]),
    )
  except Exception as e:
    logger.error(f"Error generating image {e}")
    print(f"Exception {e}")
    return -999999999

  for part in response.candidates[0].content.parts:
    if part.inline_data is not None:
      try:
        data = Imagedata(
            bytes=base64.b64encode(part.inline_data.data).decode("utf-8"),
            mime_type=part.inline_data.mime_type,
            name="generated_image.png",
            id=uuid4().hex,
            created_at=datetime.now(timezone.utc).isoformat(),
            parent_artifact_file_id=ref_image_data.id if ref_image_data else None,
            source_prompt=prompt,
        )
        session_memory.add_image(data)
        cache.set(session_id, session_memory)

        return data.id
      except Exception as e:
        logger.error(f"Error unpacking image {e}")
        print(f"Exception {e}")
  return -999999999


class ImageGenerationAgent:
  """Agent that generates images based on user prompts."""

  SUPPORTED_CONTENT_TYPES = ["text", "text/plain", "image/png"]

  def __init__(self):

    self.model = LLM(model="gemini/gemini-2.0-flash", api_key=get_api_key())

    self.image_creator_agent = Agent(
        role="Image Creation Expert",
        goal=(
            "Generate an image based on the user's text prompt.If the prompt is"
            " vague, ask clarifying questions (though the tool currently"
            " doesn't support back-and-forth within one run). Focus on"
            " interpreting the user's request and using the Image Generator"
            " tool effectively."
        ),
        backstory=(
            "You are a digital artist powered by AI. You specialize in taking"
            " textual descriptions and transforming them into visual"
            " representations using a powerful image generation tool. You aim"
            " for accuracy and creativity based on the prompt provided."
        ),
        verbose=False,
        allow_delegation=False,
        tools=[generate_image_tool],
        llm=self.model,
    )

    self.image_creation_task = Task(
        description=(
            "Receive a user prompt: '{user_prompt}'.\nAnalyze the prompt and"
            " identify if you need to create a new image or edit an existing"
            " one. Look for pronouns like this, that etc in the prompt, they"
            " might provide context, rewrite the prompt to include the"
            " context.If creating a new image, ignore any images provided as"
            " input context.Use the 'Image Generator' tool to for your image"
            " creation or modification. The tool will expect a prompt which is"
            " the {user_prompt} and the session_id which is {session_id}."
            " Optionally the tool will also expect an artifact_file_id which is "
            " sent to you as {artifact_file_id}"
        ),
        expected_output="The id of the generated image",
        agent=self.image_creator_agent,
    )

    self.image_crew = Crew(
        agents=[self.image_creator_agent],
        tasks=[self.image_creation_task],
        process=Process.sequential,
        verbose=False,
    )

  def extract_artifact_file_id(self, query):
    try:
      pattern = r'(?:id|artifact-file-id)\s+([0-9a-f]{32})'
      match = re.search(pattern, query)

      if match:
        return match.group(1)
      else:
        return None
    except Exception as e:
      return None

  def invoke(self, query, session_id) -> str:
    """Kickoff CrewAI and return the response."""
    artifact_file_id = self.extract_artifact_file_id(query)

    inputs = {"user_prompt": query, "session_id": session_id, "artifact_file_id": artifact_file_id}
    logger.info(f"Inputs {inputs}")
    print(f"Inputs {inputs}")
    response = self.image_crew.kickoff(inputs)
    return response

  async def stream(self, query: str) -> AsyncIterable[Dict[str, Any]]:
    """Streaming is not supported by CrewAI."""
    raise NotImplementedError("Streaming is not supported by CrewAI.")

  def get_image_data(self, session_id: str, image_key: str) -> Imagedata:
    """Return Imagedata given a key. This is a helper method from the agent."""
    cache = InMemoryCache()
    session_memory = SessionMemory.from_cache(cache.get(session_id))
    image_data = session_memory.get_image(image_key)
    if image_data:
      return image_data

    logger.error("Error generating image")
    return Imagedata(error="Error generating image, please try again.")
