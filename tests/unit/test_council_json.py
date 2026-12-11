import pytest

from wairu.sessions.council_json import JsonPointer, JsonSelectionError, locate_json_values


def test_json_value_ranges_preserve_roots_objects_and_array_indices():
    content = b'  {"":{},"n":[-1e+20, 50, false],"01":[null],"~1":"\\u00e7"} \r\n'
    expected = {"": content.strip(), "/": b"{}", "/n/0": b"-1e+20", "/n/2": b"false",
                "/01/0": b"null", "/~01": b'"\\u00e7"'}
    pointers = [JsonPointer.parse(text) for text in [*expected, "/n/00", "/n/-", "/n/3"]]
    ranges = locate_json_values(content, pointers)
    assert {pointer.text: content[start:end] for pointer, (start, end) in ranges.items()} == expected


@pytest.mark.parametrize("invalid", ["relative", "/~2", "/trailing~", "/" + "é" * 1024])
def test_json_pointer_rejects_malformed_or_oversized_paths(invalid):
    with pytest.raises(ValueError, match="RFC 6901"):
        JsonPointer.parse(invalid)


@pytest.mark.parametrize("invalid", [
    b'{"a":1,"\\u0061":2}', b'{"a":1,"second":{"same":1,"same":2}}', b'{"a":01}', b'{"a":NaN}',
    b'{"a":"abc\\q"}', b'{"a":1,}', b'[0,]', b'{}{}', b"[" * 130 + b"0" + b"]" * 130,
])
def test_json_selection_checks_the_entire_document(invalid):
    with pytest.raises(JsonSelectionError):
        locate_json_values(invalid, [JsonPointer.parse("/a")])
