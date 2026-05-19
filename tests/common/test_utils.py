import sys
from unittest.mock import MagicMock

# Mock common.types and common.server.server to avoid missing package errors in the test environment
# we mock these before importing common.server.utils because common.server.__init__ imports common.server.server
sys.modules["common.types"] = MagicMock()
sys.modules["common.server.server"] = MagicMock()

import unittest
from common.server.utils import are_modalities_compatible

class TestUtils(unittest.TestCase):
    def test_are_modalities_compatible_client_none(self):
        """Should return True if client_output_modes is None."""
        self.assertTrue(are_modalities_compatible(["text"], None))

    def test_are_modalities_compatible_client_empty(self):
        """Should return True if client_output_modes is empty."""
        self.assertTrue(are_modalities_compatible(["text"], []))

    def test_are_modalities_compatible_server_none(self):
        """Should return True if server_output_modes is None."""
        self.assertTrue(are_modalities_compatible(None, ["text"]))

    def test_are_modalities_compatible_server_empty(self):
        """Should return True if server_output_modes is empty."""
        self.assertTrue(are_modalities_compatible([], ["text"]))

    def test_are_modalities_compatible_match(self):
        """Should return True if there is at least one common modality."""
        self.assertTrue(are_modalities_compatible(["text", "image"], ["text"]))
        self.assertTrue(are_modalities_compatible(["text"], ["text", "audio"]))
        self.assertTrue(are_modalities_compatible(["image", "text"], ["audio", "text"]))

    def test_are_modalities_compatible_no_match(self):
        """Should return False if there are no common modalities."""
        self.assertFalse(are_modalities_compatible(["text"], ["image"]))
        self.assertFalse(are_modalities_compatible(["audio"], ["video"]))
        self.assertFalse(are_modalities_compatible(["text", "image"], ["audio", "video"]))

if __name__ == "__main__":
    unittest.main()
