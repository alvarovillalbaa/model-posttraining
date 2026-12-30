"""Pinned SFT training views and matching open-assistant generation prompts."""

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Iterator, Literal, Protocol


TEMPLATE = "model-posttraining.delimited-assistant/v1"
_ROLES = ("system", "user", "assistant")
_MAX_VIEW_BYTES = 16 * 1024 * 1024


class ChatTokenizer(Protocol):
    def artifact_bytes(self) -> bytes: ...
    def vocabulary_bytes(self) -> bytes: ...
    def inspect(self) -> dict: ...
    def encode(self, text: str) -> tuple[int, ...]: ...
    def decode(self, tokens: tuple[int, ...]) -> str: ...


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class SFTBatch:
    examples: tuple
    layout: object
    report: dict


def _unique(items):
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("duplicate JSON field")
    return data


def _pinned(raw, pin):
    if type(raw) is not bytes or sha256(raw).hexdigest() != pin:
        raise ValueError("artifact SHA-256 mismatch")


def _integer(value, limit, field):
    if type(value) is not int or not 1 <= value <= limit:
        raise ValueError(f"{field} must be an integer from 1 to {limit}")


def _bind(tokenizer, pin):
    _pinned(tokenizer.artifact_bytes(), pin)
    info = tokenizer.inspect()
    required = {"artifact_sha256", "vocabulary_sha256", "revision", "special_ids", "vocab_size"}
    if type(info) is not dict or not required <= info.keys():
        raise ValueError("incomplete tokenizer metadata")
    projection = tokenizer.vocabulary_bytes()
    _pinned(projection, info["vocabulary_sha256"])
    size, special = info["vocab_size"], info["special_ids"]
    _integer(size, 65_536, "vocabulary size")
    if (info["artifact_sha256"] != pin or type(info["revision"]) is not str
            or not info["revision"].strip() or type(special) is not dict
            or set(special) != {*_ROLES, "end", "start", "bos", "pad"}
            or any(type(i) is not int or not 0 <= i < size for i in special.values())
            or len(set(special.values())) != len(special)):
        raise ValueError("invalid tokenizer metadata or special IDs")
    vocabulary = json.loads(projection.decode("utf-8"), object_pairs_hook=_unique)
    if (vocabulary != {"schema": "token-vocabulary/v1", "special_ids": special, "vocab_size": size}
            or type(vocabulary["vocab_size"]) is not int
            or any(type(i) is not int for i in vocabulary["special_ids"].values())):
        raise ValueError("vocabulary projection differs from tokenizer")
    return info, projection


def _encode(message, tokenizer, info):
    text = message.content
    if type(text) is not str or not text.strip() or len(text.encode("utf-8")) > 16_384:
        raise ValueError("message needs nonblank text within 16384 UTF-8 bytes")
    tokens = tokenizer.encode(text)
    reserved = info["special_ids"].values()
    if (type(tokens) is not tuple or not tokens or any(
            type(i) is not int or not 0 <= i < info["vocab_size"] or i in reserved for i in tokens)):
        raise ValueError("content emitted a control or invalid token")
    if tokenizer.decode(tokens) != text:
        raise ValueError("message does not round trip")
    return tokens


def format_prompt(user: str, *, tokenizer: ChatTokenizer, tokenizer_sha256: str,
                  system: str | None = None, max_tokens: int = 2048) -> tuple[int, ...]:
    """Render the training prefix through the assistant role, ready to predict content."""
    _integer(max_tokens, 2048, "max_tokens")
    info, _ = _bind(tokenizer, tokenizer_sha256)
    ids = info["special_ids"]
    prefix = [ids["bos"]]
    messages = [Message("user", user)]
    if system is not None:
        messages.insert(0, Message("system", system))
    for message in messages:
        prefix.extend((ids["start"], ids[message.role]))
        prefix.extend(_encode(message, tokenizer, info))
        prefix.append(ids["end"])
    prefix.extend((ids["start"], ids["assistant"]))
    if len(prefix) > max_tokens:
        raise ValueError("prompt exceeds the available context")
    return tuple(prefix)


def _messages(row):
    if (type(row) is not dict or set(row) != {"record_id", "split", "messages"}
            or row["split"] != "train"):
        raise ValueError("expected a training-only SFT row")
    record_id, messages = row["record_id"], row["messages"]
    if type(record_id) is not str or not record_id.strip() or len(record_id.encode("utf-8")) > 256:
        raise ValueError("invalid record ID")
    if type(messages) is not list or not 2 <= len(messages) <= 64:
        raise ValueError("expected 2 to 64 messages")
    result = []
    expected = "user"
    for item in messages:
        if type(item) is not dict or set(item) != {"role", "content"}:
            raise ValueError("expected role and content only")
        role = item["role"]
        if role == expected:
            expected = "assistant" if role == "user" else "user"
        elif role != "system" or result:
            raise ValueError("expected optional system and alternating user and assistant messages")
        result.append(Message(role, item["content"]))
    if expected != "user":
        raise ValueError("the final message must be an assistant answer")
    return record_id, result


def _examples(raw, count, tokenizer, info, packing, size):
    lines = raw.split(b"\n", count + 1)
    if not lines[-1]:
        lines.pop()
    if len(lines) != count:
        raise ValueError("SFT view count mismatch")
    seen, examples = set(), []
    for line in lines:
        row = json.loads(line.decode("utf-8"), object_pairs_hook=_unique)
        name, messages = _messages(row)
        if name in seen:
            raise ValueError("duplicate training record ID")
        seen.add(name)
        encoded = tuple(packing.ChatMessage(m.role, _encode(m, tokenizer, info)) for m in messages)
        # BOS and start, role, end for each message. Never crop an answer.
        if 1 + sum(3 + len(message.tokens) for message in encoded) > size:
            raise ValueError("complete conversation exceeds block size")
        examples.append(packing.ChatExample(name, encoded))
    return tuple(examples)


def iter_sft_batches(raw: bytes, *, expected_sha256: str, expected_count: int,
                     tokenizer: ChatTokenizer, tokenizer_sha256: str, packing,
                     block_size: int = 128, examples_per_batch: int = 128) -> Iterator[SFTBatch]:
    """Preflight a pinned JSONL view and pack bounded chunks in stable source order."""
    _integer(block_size, 128, "block_size")
    _integer(examples_per_batch, 128, "examples_per_batch")
    _integer(expected_count, 4096, "expected_count")
    if type(raw) is not bytes or len(raw) > _MAX_VIEW_BYTES:
        raise ValueError("expected a byte view of at most 16 MiB")
    _pinned(raw, expected_sha256)
    info, projection = _bind(tokenizer, tokenizer_sha256)
    artifact = packing.load_tokenizer_artifact(
        projection, expected_sha256=info["vocabulary_sha256"], revision=info["revision"])
    policy = packing.PackingPolicy(block_size=block_size, max_example_tokens=block_size,
                                   template="delimited", include_bos=True, padding_side="right",
                                   supervision="assistant_content", supervise_message_end=False)
    options = dict(vocabulary=artifact.vocabulary, policy=policy, artifact=artifact)
    examples = _examples(raw, expected_count, tokenizer, info, packing, block_size)
    for start in range(0, len(examples), examples_per_batch):
        chunk = examples[start:start + examples_per_batch]
        layout = packing.pack_examples(chunk, **options)
        audit = packing.audit_layout(layout, chunk, **options)
        if audit.passed is not True or any(row.truncated for row in layout.examples):
            raise ValueError("SFT layout failed independent audit")
        expected = tuple(i for chat in chunk for message in chat.messages
                         if message.role == "assistant" for i in message.tokens)
        targets = tuple(i for block in layout.blocks for i in block.targets if i != -100)
        if not targets or targets != expected:
            raise ValueError("assistant-content targets differ from the input")
        tokens = sum(row.retained_length for row in layout.examples)
        encoded = json.dumps(layout.to_dict(), sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
        report = {
            "schema": "model-posttraining.sft-batch/v1", "source_sha256": expected_sha256,
            "tokenizer_sha256": tokenizer_sha256, "revision": info["revision"],
            "vocabulary_sha256": artifact.sha256, "layout_sha256": sha256(encoded).hexdigest(),
            "template": TEMPLATE, "source_count": expected_count, "offset": start,
            "examples": len(chunk), "blocks": len(layout.blocks), "block_size": block_size,
            "tokens": tokens, "padding": len(layout.blocks) * block_size - tokens,
            "targets": len(targets),
        }
        yield SFTBatch(chunk, layout, report)


def build_sft_batch(raw: bytes, *, expected_sha256: str, expected_count: int,
                    tokenizer: ChatTokenizer, tokenizer_sha256: str, packing,
                    block_size: int = 128) -> SFTBatch:
    """Require the entire training view to fit one audited batch."""
    _integer(expected_count, 128, "expected_count")
    return next(iter_sft_batches(raw, expected_sha256=expected_sha256, expected_count=expected_count,
                                 tokenizer=tokenizer, tokenizer_sha256=tokenizer_sha256,
                                 packing=packing, block_size=block_size))
