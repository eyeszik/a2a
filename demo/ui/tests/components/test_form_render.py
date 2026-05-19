import sys
from unittest.mock import MagicMock

# Mock mesop to avoid importing issues
sys.modules['mesop'] = MagicMock()

import json  # noqa: E402
import dataclasses  # noqa: E402
from components.form_render import make_form_elements, FormElement, FormState  # noqa: E402

def test_make_form_elements_with_string_validation():
    form_info = {
        "form": {
            "properties": {
                "email": {
                    "title": "Email Address",
                    "type": "string",
                    "format": "email",
                    "pattern": "^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\\.[a-zA-Z0-9-.]+$",
                    "description": "Your main contact email"
                }
            }
        }
    }

    elements = make_form_elements(form_info)
    assert len(elements) == 1

    elem = elements[0]
    assert elem.name == "email"
    assert elem.label == "Email Address"
    assert elem.formType == "email"

    assert "pattern" in elem.formDetails
    assert elem.formDetails["pattern"] == "^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\\.[a-zA-Z0-9-.]+$"
    assert "format" in elem.formDetails
    assert elem.formDetails["format"] == "email"
    assert "description" in elem.formDetails
    assert elem.formDetails["description"] == "Your main contact email"

def test_make_form_elements_with_numeric_validation():
    form_info = {
        "form": {
            "properties": {
                "age": {
                    "title": "Age",
                    "type": "integer",
                    "minimum": 18,
                    "maximum": 120,
                    "multipleOf": 1
                },
                "username": {
                    "title": "Username",
                    "type": "string",
                    "minLength": 4,
                    "maxLength": 20
                }
            }
        }
    }

    elements = make_form_elements(form_info)
    assert len(elements) == 2

    age_elem = next(e for e in elements if e.name == "age")
    assert age_elem.formDetails["minimum"] == 18
    assert age_elem.formDetails["maximum"] == 120
    assert age_elem.formDetails["multipleOf"] == 1
    assert type(age_elem.formDetails["minimum"]) is int

    username_elem = next(e for e in elements if e.name == "username")
    assert username_elem.formDetails["minLength"] == 4
    assert username_elem.formDetails["maxLength"] == 20
    assert type(username_elem.formDetails["minLength"]) is int

def test_make_form_elements_with_list_validation():
    form_info = {
        "form": {
            "properties": {
                "status": {
                    "title": "Status",
                    "enum": ["active", "inactive", "pending"],
                    "examples": ["active"]
                }
            }
        }
    }

    elements = make_form_elements(form_info)
    assert len(elements) == 1

    elem = elements[0]
    assert "enum" in elem.formDetails
    assert elem.formDetails["enum"] == ["active", "inactive", "pending"]
    assert "examples" in elem.formDetails
    assert elem.formDetails["examples"] == ["active"]

def test_make_form_elements_with_boolean_required():
    form_info = {
        "form": {
            "properties": {
                "agree_terms": {
                    "title": "Agree to Terms",
                    "type": "boolean",
                    "required": True,
                    "default": False
                }
            }
        }
    }

    elements = make_form_elements(form_info)
    assert len(elements) == 1

    elem = elements[0]
    assert elem.required is True
    assert "required" in elem.formDetails
    assert elem.formDetails["required"] is True
    assert "default" in elem.formDetails
    assert elem.formDetails["default"] is False

def test_make_form_elements_unknown_keys_omitted():
    form_info = {
        "form": {
            "properties": {
                "city": {
                    "title": "City",
                    "type": "string",
                    "internal_id": "12345",
                    "db_column": "city_name",
                    "placeholder": "Enter city"
                }
            }
        }
    }

    elements = make_form_elements(form_info)
    assert len(elements) == 1

    elem = elements[0]
    assert "placeholder" in elem.formDetails
    assert "internal_id" not in elem.formDetails
    assert "db_column" not in elem.formDetails

def test_make_form_elements_empty_values_omitted():
    form_info = {
        "form": {
            "properties": {
                "notes": {
                    "title": "Notes",
                    "description": "",
                    "pattern": None,
                    "enum": [],
                    "maxLength": 100,
                }
            }
        }
    }

    elements = make_form_elements(form_info)
    assert len(elements) == 1

    elem = elements[0]
    assert "maxLength" in elem.formDetails
    assert "description" not in elem.formDetails
    assert "pattern" not in elem.formDetails
    assert "enum" not in elem.formDetails

def test_form_element_serialization():
    elem = FormElement(
        name="test",
        label="Test",
        formDetails={
            "minLength": 5,
            "pattern": "^[a-z]+$",
            "enum": ["a", "b"]
        }
    )

    form = FormState(
        message_id="msg123",
        data={},
        errors={},
        elements=[elem]
    )

    # Should not raise exception
    form_dict = dataclasses.asdict(form)
    json_str = json.dumps(form_dict)

    # Should deserialize properly
    form_restored = FormState(**json.loads(json_str))

    restored_elem = form_restored.elements[0]
    assert restored_elem.name == "test"
    assert restored_elem.formDetails["minLength"] == 5
    assert restored_elem.formDetails["pattern"] == "^[a-z]+$"
    assert restored_elem.formDetails["enum"] == ["a", "b"]
