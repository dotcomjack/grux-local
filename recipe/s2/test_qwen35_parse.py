#!/usr/bin/env python3
"""s2/qwen35_parse.py against Ollama 0.40.8's own parser tests (model/parsers/qwen3coder_test.go, the cases that apply to
a whole reply with done true) and against replies Ollama itself parsed (s2/fixtures/qwen35_pairs.jsonl: raw text from
the box's runner beside the message /api/chat returned for the same sample, s2/grpo_capture.py, 2026-12-05).

  python3 recipe/s2/test_qwen35_parse.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen35_parse as q  # noqa: E402

fails = 0


def check(label, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS  " if ok else "FAIL  ") + label + ("" if ok else f"  [{str(detail)[:300]}]"))


def tool(name, props):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": props}}}


# qwen3coder_test.go TestQwenParserStreaming, read whole. The server never flushes Qwen3CoderParser at the end (the MLX
# runner's last chunk is Done with empty content, and qwen35.go's content state returns on an empty buffer), so what
# the streaming parser withholds at the end is never sent.
ev = q.split_events
check("content before a tool call is cut at the tag, its trailing space dropped",
      ev("hi there <tool_call>x</tool_call>") == [("content", "hi there"), ("call", "x")], ev("hi there <tool_call>x</tool_call>"))
check("two calls with content around them: before1, call, after1, call, after2",
      ev("before1<tool_call>in tool call</tool_call>after1<tool_call>in tool call 2</tool_call>after2") ==
      [("content", "before1"), ("call", "in tool call"), ("content", "after1"), ("call", "in tool call 2"),
       ("content", "after2")])
check("whitespace after a close tag that text follows is kept (the tag ends its chunk), trailing whitespace is never sent",
      ev("<tool_call>a</tool_call>\n\n  done \n") == [("call", "a"), ("content", "\n\n  done")])
check("whitespace between two calls is dropped (it lands before the next open tag)",
      ev("<tool_call>a</tool_call>\n<tool_call>b</tool_call>") == [("call", "a"), ("call", "b")])
check("an unclosed call is never sent, nor the whitespace before its open tag",
      ev("ok <tool_call>\n<function=x>") == [("content", "ok")])
check("a partial open tag at the end is withheld with the whitespace before it", ev("text <tool_") == [("content", "text")])
check("a partial tag that is not one is content", ev("a <toolbox> b") == [("content", "a <toolbox> b")])
check("Go's whitespace, not Python's: U+001C is not trimmed before a tag",
      ev("a\x1c<tool_call>b</tool_call>") == [("content", "a\x1c"), ("call", "b")])

# TestQwenXMLTransform
raw = "<function=get_current_temperature>\n<parameter=location>\nSan Francisco\n</parameter>\n</function>"
check("transformToXML: the simple example",
      q.transform_to_xml(raw) == '<function name="get_current_temperature">\n<parameter name="location">\nSan Francisco\n'
      "</parameter>\n</function>")
check("transformToXML: quotes in a name are escaped",
      q.transform_to_xml('<function="get current temperature">') == '<function name="&#34;get current temperature&#34;">')
check("transformToXML: an ampersand in a value is escaped",
      "San Francisco &amp; San Jose" in q.transform_to_xml("<function=f>\n<parameter=l>\nSan Francisco & San Jose\n"
                                                             "</parameter>\n</function>"))

# TestQwenToolCallValueParsing (the decimal cases; hex floats are not ported)
for desc, raw_v, types, want in [
        ("no type: a string", "some-string", [], "some-string"),
        ("one leading and one trailing newline dropped", "\nsome-string\n", [], "some-string"),
        ("at most one each", "\n\nsome-string\n\n", [], "\nsome-string\n"),
        ("a newline must be first to be dropped", " \nsome-string\n ", [], " \nsome-string\n "),
        ("number 123 is an int", "123", ["number"], 123),
        ("integer 42", "42", ["integer"], 42), ("negative integer", "-100", ["integer"], -100),
        ("leading zeros", "007", ["integer"], 7), ("past int32", "2147483648", ["integer"], 2147483648),
        ("float", "3.14", ["number"], 3.14), ("100.0 is an int", "100.0", ["number"], 100),
        ("1.23e5 is an int", "1.23e5", ["number"], 123000), ("1.5e-3", "1.5e-3", ["number"], 0.0015),
        ("integer that is not one stays text", "4.5", ["integer"], "4.5"),
        ("integer with spaces stays text (ParseInt is strict)", " 4", ["integer"], " 4"),
        ("boolean True", "True", ["boolean"], True), ("boolean junk is false when it is the only type", "yes",
                                                      ["boolean"], False),
        ("boolean junk falls through a union", "yes", ["boolean", "string"], "yes"),
        ("null wins over every type", "NULL", ["integer"], None),
        ("array", "[1, 2]", ["array"], [1, 2]), ("bad array stays text", "[1,", ["array"], "[1,"),
        ("object", '{"a": 1}', ["object"], {"a": 1}),
        ("union string|number takes the number", "123", ["string", "number"], 123),
        ("1e400 is out of range: text", "1e400", ["number"], "1e400")]:
    got = q.parse_value(raw_v, types)
    check(f"parseValue: {desc}", got == want and type(got) is type(want), (got, want))

tools = [tool("set_timer", {"minutes": {"type": "integer"}, "label": {"type": "string"}, "loud": {"type": "boolean"}}),
         tool("pick", {"n": {"anyOf": [{"type": "integer"}, {"type": "null"}]}})]
msg = q.parse("Sure.\n\n<tool_call>\n<function=set_timer>\n<parameter=minutes>\n5\n</parameter>\n<parameter=label>\n"
              "tea & cake\n</parameter>\n<parameter=loud>\nTrue\n</parameter>\n</function>\n</tool_call>", tools)
check("a whole reply: content, then a call typed by its tool's schema",
      msg == {"role": "assistant", "content": "Sure.", "tool_calls": [{"function": {
          "index": 0, "name": "set_timer", "arguments": {"minutes": 5, "label": "tea & cake", "loud": True}}}]}, msg)
check("anyOf types are read: integer", q.parse("<tool_call>\n<function=pick>\n<parameter=n>\n3\n</parameter>\n"
                                               "</function>\n</tool_call>", tools)["tool_calls"][0]["function"][
          "arguments"] == {"n": 3})
check("a tool not offered: its arguments stay strings", q.parse("<tool_call>\n<function=other>\n<parameter=n>\n3\n"
                                                                 "</parameter>\n</function>\n</tool_call>", tools)[
          "tool_calls"][0]["function"]["arguments"] == {"n": "3"})
check("two calls are indexed 0 and 1", [c["function"]["index"] for c in q.parse(
    "<tool_call>\n<function=a>\n</function>\n</tool_call>\n<tool_call>\n<function=b>\n</function>\n</tool_call>")[
    "tool_calls"]] == [0, 1])
for bad in ("<tool_call>\n<function=a>\n<parameter=x>\n1\n</function>\n</tool_call>",
            "<tool_call>\n<function=a>\n<parameter=x>\n1\n</parameter>\n</tool_call>",
            "<tool_call>\n<function=a>\n\x01\n</function>\n</tool_call>"):
    try:
        q.parse(bad)
        check(f"a malformed call raises, as Ollama fails the request: {bad[12:40]!r}", False, "no error")
    except q.ParseError:
        check(f"a malformed call raises, as Ollama fails the request: {bad[12:40]!r}", True)
try:
    q.parse('<tool_call>\n<function name="&#1114112;">\n</function>\n</tool_call>')
    check("a character entity past U+10FFFF raises ParseError, not ValueError", False, "no error")
except q.ParseError:
    check("a character entity past U+10FFFF raises ParseError, not ValueError", True)
v = q.parse('<tool_call>\n<function name="&#xD800;">\n</function>\n</tool_call>')
check("a surrogate reference reads as U+FFFD (Go's string(rune(n)))", v["tool_calls"][0]["function"]["name"] == "\ufffd", v)
for ref in ("&#1;", "&#0;", "&#xFFFE;"):
    try:
        q.parse(f'<tool_call>\n<function name="{ref}">\n</function>\n</tool_call>')
        check(f"a reference to an illegal character ({ref}) raises, as Go's range check does", False, "no error")
    except q.ParseError:
        check(f"a reference to an illegal character ({ref}) raises, as Go's range check does", True)
v = q.parse('<tool_call>\n<function name="a&#xD;b">\n<parameter=v>\nx\r\ny\n</parameter>\n</function>\n</tool_call>')
check("a raw \\r\\n in a value becomes \\n; a reference &#xD; (reachable only in a literal name attribute) stays \\r",
      v["tool_calls"][0]["function"]["name"] == "a\rb" and v["tool_calls"][0]["function"]["arguments"] == {"v": "x\ny"}, v)
v = q.parse("<tool_call>\n<function=f>\n<parameter=v>\n<caf\u00e9=1>\n</parameter>\n</function>\n</tool_call>")
check("RE2's \\w is ASCII: <caf\u00e9=1> in a value stays as written",
      v["tool_calls"][0]["function"]["arguments"] == {"v": "<caf\u00e9=1>"}, v)
check("text after the root's end is never read (an illegal character there is no error)",
      q.parse("<tool_call>\n<function=f>\n</function>\x01\n</tool_call>")["tool_calls"][0]["function"]["name"] == "f")
check("same_message ignores call ids", q.same_message(
    {"content": "", "tool_calls": [{"id": "call_1", "function": {"index": 0, "name": "a", "arguments": {}}}]},
    {"content": "", "tool_calls": [{"id": "call_2", "function": {"index": 0, "name": "a", "arguments": {}}}]}))

fx = os.path.join(HERE, "fixtures", "qwen35_pairs.jsonl")
pairs = [json.loads(l) for l in open(fx)] if os.path.exists(fx) else []
diff = [p["id"] for p in pairs if not q.same_message(q.parse(p["raw"], p["tools"]), p["message"])]
check(f"replies Ollama 0.40.8 parsed on the box: {len(pairs) - len(diff)} of {len(pairs)} agree",
      len(pairs) >= 30 and not diff, diff[:5] or f"{len(pairs)} pairs in {fx}")

print("SELF-TEST", "PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
