import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils import extract_citations


class MockCitation:
    def __init__(self, citation_number, line_numbers):
        self.citation_number = citation_number
        self.line_numbers = line_numbers


def test_extract_valid_single_line():
    doc = "<line idx='0'>Hello</line>\n<line idx='1'>World</line>\n"
    citations = [MockCitation(citation_number=1, line_numbers=[0])]
    res = extract_citations(doc, citations)
    assert res == {1: ["Hello"]}


def test_extract_first_and_last_line():
    doc = "<line idx='0'>First</line>\n<line idx='1'>Middle</line>\n<line idx='2'>Last</line>\n"
    citations = [MockCitation(citation_number=1, line_numbers=[0, 2])]
    res = extract_citations(doc, citations)
    assert res == {1: ["First", "Last"]}


def test_extract_multi_line():
    doc = "<line idx='0'>Line 0</line>\n<line idx='1'>Line 1</line>\n<line idx='2'>Line 2</line>\n"
    citations = [MockCitation(citation_number=1, line_numbers=[0, 1])]
    res = extract_citations(doc, citations)
    assert res == {1: ["Line 0", "Line 1"]}


def test_extract_repeated_line_text():
    doc = "<line idx='0'>Repeat</line>\n<line idx='1'>Unique</line>\n<line idx='2'>Repeat</line>\n"
    citations = [MockCitation(citation_number=1, line_numbers=[2])]
    res = extract_citations(doc, citations)
    assert res == {1: ["Repeat"]}


def test_extract_empty_document():
    doc = ""
    citations = [MockCitation(citation_number=1, line_numbers=[0])]
    res = extract_citations(doc, citations)
    assert res == {}


def test_extract_no_citations():
    doc = "<line idx='0'>Hello</line>\n"
    citations = []
    res = extract_citations(doc, citations)
    assert res == {}


def test_extract_negative_line_number():
    doc = "<line idx='0'>Hello</line>\n"
    citations = [MockCitation(citation_number=1, line_numbers=[-1])]
    res = extract_citations(doc, citations)
    assert res == {}


def test_extract_out_of_range_line_number():
    doc = "<line idx='0'>Hello</line>\n"
    citations = [MockCitation(citation_number=1, line_numbers=[99])]
    res = extract_citations(doc, citations)
    assert res == {}


def test_extract_malformed_line_marker():
    doc = "<line idx='0'>Valid</line>\n<line id='1'>Malformed</line>\n<line idx='2'>Valid2</line>\n"
    citations = [MockCitation(citation_number=1, line_numbers=[1, 2])]
    res = extract_citations(doc, citations)
    assert res == {1: ["Valid2"]}


def test_extract_mixed_valid_invalid_lines():
    doc = "<line idx='0'>Valid</line>\n"
    citations = [MockCitation(citation_number=1, line_numbers=[0, 99, -1])]
    res = extract_citations(doc, citations)
    assert res == {1: ["Valid"]}
