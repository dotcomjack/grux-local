"""Ollama 0.40.8's qwen3.5 reply parser, in Python: raw model text in, the chat message Ollama returns out.

A GRPO rollout made outside Ollama (Hugging Face generate) must be scored on the message Grux would have received, and
eval_run stores only that parsed message (eval_run.one_local). This is a line-for-line port of
model/parsers/qwen35.go and qwen3coder.go at tag v0.40.8 (commit f580b548), for think false, the only way Grux calls
(suite.THINK, local_turn.chat_request_v331): Qwen35Parser.Init then starts in its content state and hands every byte to
Qwen3CoderParser. The MLX runner's last chunk is Done with empty content (mlxrunner/pipeline.go decode), and
Qwen35Parser.eat returns at once on an empty buffer (qwen35.go, content state), so Qwen3CoderParser.Add never sees
done=true: what it withheld at the end (trailing whitespace, a partial "<tool_call>" prefix and the whitespace before
it, an unclosed call) is never sent. The runner also sends one token per chunk (mlxrunner/pipeline.go decode), and
<tool_call> and </tool_call> are single added tokens in Qwen 3.5 (ids 248058 and 248059, tokenizer_config.json), so a
close tag always ends its chunk: qwen3coder.go's TrimLeftFunc after it sees nothing, and whitespace after a call that
text follows is kept (Ollama's one-step unit test trims it; the server never feeds a reply in one step). The reply is
that parser run token by token, without its done flush.

  parse(raw, tools) -> {"role": "assistant", "content": str, "tool_calls": [{"function": {"index", "name",
                                                                                         "arguments"}}]}

Proven against the server on captured pairs (s2/grpo_capture.py); `id` (random per call) is not reproduced. A tool call
Ollama cannot read as XML is an error there (the whole request fails); here it raises ParseError.
"""
import json
import math
import re

TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"
# Go's unicode.IsSpace (the White_Space property): Python's str.isspace also counts U+001C to U+001F, Go does not.
_GO_SPACE = set("\t\n\v\f\r \u0085      　") | {chr(c) for c in range(0x2000, 0x200b)}
# RE2's \w and \s are ASCII ([0-9A-Za-z_], [\t\n\f\r ]); Python's are Unicode unless re.ASCII.
_TAG = re.compile(r"<(\w+)=([^>]+)>", re.ASCII)                                   # qwenTagRegex
_XML_TAG = re.compile(r'</?(?:function|parameter)(?:[\t\n\f\r ]+name="[^"]*")?>')  # qwenXMLTagRegex
_INT = re.compile(r"[+-]?[0-9]+\Z")                                      # strconv.ParseInt(s, 10, 64)
_FLOAT = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*(?:[eE][+-]?[0-9]+)?|\.[0-9]+(?:[eE][+-]?[0-9]+)?|"
                    r"inf|infinity|nan)\Z", re.I)                        # strconv.ParseFloat, decimal forms
INT64 = (-(2 ** 63), 2 ** 63 - 1)


class ParseError(ValueError):
    pass


def rstrip_go(s):
    i = len(s)
    while i and s[i - 1] in _GO_SPACE:
        i -= 1
    return s[:i]


def lstrip_go(s):
    i = 0
    while i < len(s) and s[i] in _GO_SPACE:
        i += 1
    return s[i:]


def overlap(s, tag):
    """The longest suffix of s that is a proper prefix of tag (qwen3coder.go overlap)."""
    for n in range(min(len(s), len(tag) - 1), 0, -1):
        if s.endswith(tag[:n]):
            return n
    return 0


def split_events(text):
    """Qwen3CoderParser.eat over the whole text, never flushed: [("content", s) | ("call", raw)]. At the end, content
    loses its trailing whitespace, or a partial open tag and the whitespace before it; an unclosed call is dropped."""
    events, acc, collecting = [], text, False
    while True:
        if not collecting:
            if TOOL_OPEN in acc:
                before, acc = acc.split(TOOL_OPEN, 1)
                before = rstrip_go(before)
                if before:
                    events.append(("content", before))
                collecting = True
                continue
            n = overlap(acc, TOOL_OPEN)
            keep = rstrip_go(acc[:len(acc) - n])   # the unambiguous part eat emits; the rest stays withheld
            if keep:
                events.append(("content", keep))
            return events
        if TOOL_CLOSE in acc:
            before, after = acc.split(TOOL_CLOSE, 1)
            events.append(("call", before))
            acc, collecting = after, False   # the close tag ends its chunk: the trim after it sees nothing
            continue
        return events   # an unclosed call: held for a close tag that never comes


def _xml_escape_attr(s):
    """encoding/xml.EscapeText, which transformToXML applies to a tag's name."""
    out = []
    for ch in s:
        out.append({'"': "&#34;", "'": "&#39;", "&": "&amp;", "<": "&lt;", ">": "&gt;", "\t": "&#x9;",
                    "\n": "&#xA;", "\r": "&#xD;"}.get(ch, ch))
    return "".join(out)


def transform_to_xml(raw):
    """transformToXML: <tag=abc> becomes <tag name="abc">, and text between the function and parameter tags is escaped."""
    t = _TAG.sub(lambda m: f'<{m.group(1)} name="{_xml_escape_attr(m.group(2))}">', raw)
    out, last = [], 0
    for m in _XML_TAG.finditer(t):
        out.append(t[last:m.start()].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        out.append(m.group(0))
        last = m.end()
    out.append(t[last:].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    return "".join(out)


def _legal_xml_char(ch):
    c = ord(ch)
    return c in (0x9, 0xA, 0xD) or 0x20 <= c <= 0xD7FF or 0xE000 <= c <= 0xFFFD or 0x10000 <= c <= 0x10FFFF


_ENTITY = re.compile(r"&(#x[0-9a-fA-F]+|#[0-9]+|amp|lt|gt|quot|apos);")


def _unescape(s):
    def one(m):
        e = m.group(1)
        if e[0] == "#":
            n = int(e[2:], 16) if e[1] in "xX" else int(e[1:])
            if n > 0x10FFFF:   # Go: n <= unicode.MaxRune or "invalid character entity"
                raise ParseError(f"invalid character entity &{e};")
            c = "\ufffd" if 0xD800 <= n <= 0xDFFF else chr(n)   # string(rune(n))
            if not _legal_xml_char(c):   # text() range-checks every rune of its result, references included
                raise ParseError(f"illegal character code U+{n:04X}")
            return c
        return {"amp": "&", "lt": "<", "gt": ">", "quot": '"', "apos": "'"}[e]
    if "&" in _ENTITY.sub("", s):
        raise ParseError("invalid character entity")
    return _ENTITY.sub(one, s)


def _newlines(raw):
    """text() rewrites a raw \r\n or \r to \n before references are decoded (a decoded &#xD; stays \r)."""
    return raw.replace("\r\n", "\n").replace("\r", "\n")


_ELEM = re.compile(r'<(/?)(function|parameter)(?:[\t\n\f\r ]+name="([^"]*)")?>')


def unmarshal_function(xml):
    """xml.Unmarshal into XMLFunctionCall: the first <function> element, its name attribute and each direct
    <parameter>'s character data. The input is transform_to_xml's output, so the only elements are function and
    parameter tags; anything Go's decoder would refuse up to the root's end (an unclosed or crossed tag, an illegal
    character) raises. Text after the root's end is never read, as Unmarshal never reads it."""
    def legal(t):
        for ch in t:
            if not _legal_xml_char(ch):
                raise ParseError(f"illegal character code U+{ord(ch):04X}")
        return t
    stack, name, params, root_seen = [], None, [], False
    pos = 0
    for m in _ELEM.finditer(xml):
        text = legal(xml[pos:m.start()])
        legal(m.group(0))   # an attribute value is read too
        pos = m.end()
        closing, tag, attr = m.group(1) == "/", m.group(2), m.group(3)
        if stack and stack[-1][0] == "parameter" and stack[-1][2] is not None:
            stack[-1][2].append(text)
        if not closing:
            if not stack and root_seen:
                break   # Unmarshal stops after the first element
            frame = [tag, attr, [] if tag == "parameter" and len(stack) == 1 else None]
            if not stack:
                root_seen = True
                if tag != "function":
                    raise ParseError(f"expected element type <function> but have <{tag}>")
                name = _unescape(_newlines(attr)) if attr is not None else ""
            stack.append(frame)
        else:
            if not stack or stack[-1][0] != tag:
                raise ParseError(f"element <{stack[-1][0] if stack else '?'}> closed by </{tag}>")
            frame = stack.pop()
            if frame[2] is not None:
                value = _unescape(_newlines("".join(frame[2])))
                params.append((_unescape(_newlines(frame[1])) if frame[1] is not None else "", value))
            if not stack:
                return name, params
    legal(xml[pos:])
    if not root_seen:
        raise ParseError("EOF")
    raise ParseError("XML syntax error: unexpected EOF")


def _types(prop):
    if prop.get("anyOf"):
        out = []
        for p in prop["anyOf"]:
            t = p.get("type")
            out += t if isinstance(t, list) else ([t] if t else [])
        return out
    t = prop.get("type")
    return t if isinstance(t, list) else ([t] if t else [])


def parse_value(raw, types):
    """parseValue: one leading and one trailing newline dropped, then the schema's type in Ollama's order."""
    if raw.startswith("\n"):
        raw = raw[1:]
    if raw.endswith("\n"):
        raw = raw[:-1]
    if raw.lower() == "null":
        return None
    if not types:
        return raw
    ts = set(types)
    if "boolean" in ts:
        if raw.lower() in ("true", "false"):
            return raw.lower() == "true"
        if len(types) == 1:
            return False
    if "integer" in ts:
        if _INT.match(raw) and INT64[0] <= int(raw) <= INT64[1]:
            return int(raw)   # Go's int or int64: one JSON number either way
        if len(types) == 1:
            return raw
    if "number" in ts:
        f = float(raw) if _FLOAT.match(raw) else None
        if f is not None and math.isinf(f) and "inf" not in raw.lower():
            f = None   # ParseFloat's ErrRange (1e400): an error there, so the string fallback
        if f is not None:
            if math.isfinite(f) and f == math.trunc(f):
                return int(f)
            return f
        if len(types) == 1:
            return raw
    if "array" in ts:
        try:
            v = json.loads(raw)
            if isinstance(v, list) or v is None:   # Go unmarshals JSON null into a nil slice: nil, then encoded null
                return v
        except ValueError:
            pass
        if len(types) == 1:
            return raw
    if "object" in ts:
        try:
            v = json.loads(raw)
            if isinstance(v, dict) or v is None:
                return v
        except ValueError:
            pass
        if len(types) == 1:
            return raw
    return raw


def parse_tool_call(raw, tools):
    name, params = unmarshal_function(transform_to_xml(raw))
    props = {}
    for t in tools or []:
        fn = t.get("function") or {}
        if fn.get("name") == name:
            props = (fn.get("parameters") or {}).get("properties") or {}
            break
    args = {}
    for pname, value in params:
        args[pname] = parse_value(value, _types(props.get(pname) or {}))
    return {"name": name, "arguments": args}


def parse(raw, tools=None, think=False):
    """The message Ollama 0.40.8 returns for this raw reply text (think false only)."""
    if think:
        raise ValueError("only think false is ported (Grux sends think false on every call)")
    content, calls = [], []
    for kind, s in split_events(raw):
        if kind == "content":
            content.append(s)
        else:
            call = parse_tool_call(s, tools)
            calls.append({"function": {"index": len(calls), "name": call["name"], "arguments": call["arguments"]}})
    msg = {"role": "assistant", "content": "".join(content)}
    if calls:
        msg["tool_calls"] = calls
    return msg


def same_message(ours, theirs):
    """True when two messages agree on content and on every tool call's name, arguments and index (ids ignored)."""
    def calls(m):
        return [{"index": (c.get("function") or {}).get("index"), "name": (c.get("function") or {}).get("name"),
                 "arguments": (c.get("function") or {}).get("arguments") or {}} for c in m.get("tool_calls") or []]
    return (ours.get("content") or "") == (theirs.get("content") or "") and calls(ours) == calls(theirs)
