import json

from prism.schema import LABEL_SCHEMA, Prediction, extract_json, parse_prediction, response_format

VALID = {
    "offensive": "Offensive",
    "direction": "Directed",
    "target": "Community",
    "sentiment": "negative",
    "confidence": 80,
    "rationale": "targets a community",
    "used_background": False,
    "background_seems_accurate": 50,
}


def test_label_schema_shape():
    assert LABEL_SCHEMA["additionalProperties"] is False
    assert set(LABEL_SCHEMA["required"]) == set(VALID.keys())
    assert LABEL_SCHEMA["properties"]["offensive"]["enum"] == ["Offensive", "Non_Offensive"]


def test_response_format_shape():
    rf = response_format()
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == "meme_label"
    assert rf["json_schema"]["strict"] is True
    assert rf["json_schema"]["schema"] is LABEL_SCHEMA


def test_response_format_accepts_custom_schema():
    schema = {"type": "object", "additionalProperties": False, "required": ["event"], "properties": {"event": {"type": "string"}}}
    rf = response_format(schema, name="entities")
    assert rf["json_schema"]["name"] == "entities"
    assert rf["json_schema"]["schema"] is schema


def test_extract_json_returns_any_object():
    fenced = '```json\n{"event": "e", "entities": ["A"]}\n```'
    assert extract_json(fenced) == {"event": "e", "entities": ["A"]}
    assert extract_json("no json here") is None
    assert extract_json(None) is None


def test_parse_prediction_plain_json():
    pred = parse_prediction(json.dumps(VALID))
    assert isinstance(pred, Prediction)
    assert pred.offensive == "Offensive"


def test_parse_prediction_code_fence():
    text = f"```json\n{json.dumps(VALID)}\n```"
    pred = parse_prediction(text)
    assert pred is not None
    assert pred.confidence == 80


def test_parse_prediction_extra_prose_around_json():
    text = f"Sure, here is the answer:\n{json.dumps(VALID)}\nHope that helps."
    pred = parse_prediction(text)
    assert pred is not None


def test_parse_prediction_invalid_json_returns_none():
    assert parse_prediction("not json at all") is None


def test_parse_prediction_missing_required_field_returns_none():
    bad = dict(VALID)
    del bad["confidence"]
    assert parse_prediction(json.dumps(bad)) is None


def test_parse_prediction_empty_returns_none():
    assert parse_prediction("") is None
