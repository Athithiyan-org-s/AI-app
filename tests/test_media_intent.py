"""Routing regressions. No model files or running services required."""
import pytest

from ai_app.media_intent import media_intent
from ai_app.router import classify_request


@pytest.mark.parametrize("query,expected", [
    ("Does you have capabilit to create 3d image?", "image_capability"),
    ("Can you generate images?", "image_capability"),
    ("What types of images can you generate?", "image_capability"),
    ("Can you write Python code?", "code_capability"),
    ("Can you analyze documents?", "document_capability"),
    ("Explain how to generate an image of a car.", "prompt"),
    ("Give me a prompt to generate a 3D image.", "prompt"),
    ("Can you analyze this picture?", "analysis"),
    ("Create an editable GLB model", "mesh"),
    ("Do not draw a lion", "text"),
    ('Review this: "Create an image of a car"', "text"),
    ("Create an image", "clarify"),
    ("Create an image of a mountain landscape.", "generate"),
    ("Draw a realistic lion.", "generate"),
    ("Make a 3D-style product render of a smartphone.", "generate"),
    ("Can you create an image of a red sports car for me?", "generate"),
    ("Make it darker", "edit"),
    ("Generate another version", "regenerate"),
    ("Download this image", "download"),
])
def test_outer_request_controls_diffusion(query, expected):
    assert media_intent(query) == expected
    assert classify_request(query).needs_image_gen == (expected == "generate")
