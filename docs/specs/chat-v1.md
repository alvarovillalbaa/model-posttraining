# Format a supervised chat

[The formatter](../../src/model_posttraining/chat.py) turns an admitted
training JSONL view into Model Data examples and packed blocks. Supply
the expected count and SHA-256 from the verified SFT view receipt. Supply
the tokenizer hash independently from the selected tokenizer artifact.
The formatter checks consistency. The caller owns source approval, family
separation, withdrawal checks and control of evaluation data.

## Wire format

Each UTF-8 JSON line contains `record_id`, `split` equal to `train` and
`messages`. Each message has `role` and nonblank `content`. An optional
system message comes first, followed by one or more complete user and
assistant turns. The final message must be from the assistant. Duplicate
JSON fields, repeated record IDs, extra fields and nontraining rows fail.

The fixed `model-posttraining.delimited-assistant/v1` template starts each
example with BOS and renders every message as start, role, content and
end. Content must round-trip exactly and cannot emit reserved IDs.
`format_prompt` renders the optional system and user turn followed by
start and the assistant role. Its final position predicts the first
answer token.

For a user input of `U` and response of `A`, the fixed UTF-16 tokenizer
gives the following first block at width 10.

| Field | Values |
| --- | --- |
| Tokens | `6 5 1 85 3 5 2 65 3 4` |
| Targets | `-100 -100 -100 -100 -100 -100 65 -100 -100 -100` |
| Open assistant prompt | `6 5 1 85 3 5 2` |

The assistant role predicts the first content token. All assistant content
is supervised, including earlier turns. The end marker contributes no
target. The caller must enforce a generation length limit. A terminator
cannot be assumed to have been learned from this supervision.

Use the supplied `attention_mask` and `position_ids` for packed inputs.
Message ends occur inside an example. The assistant must be able to
attend to the user prefix across that boundary. Examples cannot attend
to one another even when they share a block.

## Worked example

This example uses authored bytes and computes their pins locally for
demonstration. In a real handoff use the independently retained pins.

```python
from hashlib import sha256
import model_data
from model_tokenizers.utf16 import UTF16Tokenizer
from model_posttraining.chat import build_sft_batch, format_prompt

raw = (b'{"record_id":"example","split":"train","messages":['
       b'{"role":"user","content":"U"},{"role":"assistant","content":"A"}]}\n')
tokenizer = UTF16Tokenizer()
options = {"tokenizer": tokenizer,
           "tokenizer_sha256": sha256(tokenizer.artifact_bytes()).hexdigest()}
batch = build_sft_batch(raw, expected_sha256=sha256(raw).hexdigest(),
                        expected_count=1, packing=model_data, block_size=10, **options)
block, = batch.layout.blocks
prefix = format_prompt("U", max_tokens=7, **options)
assert prefix == block.token_ids[:7]
assert block.targets[len(prefix) - 1] == ord("A")
assert batch.report["targets"] == 1
```

The tokenizer contract requires `artifact_bytes`, `vocabulary_bytes`,
`inspect`, `encode` and `decode`. The projection is a
`token-vocabulary/v1` document with seven distinct reserved token IDs.
Model Data supplies `ChatExample`, `ChatMessage`, `PackingPolicy`,
`load_tokenizer_artifact`, `pack_examples` and `audit_layout`. The caller
selects both modules explicitly. The formatter has no provider or training
dependency.

## Bounds and handoff

* `build_sft_batch` accepts 1–128 examples. `iter_sft_batches` accepts up
  to 4,096 examples and takes `examples_per_batch` from 1 to 128. It checks
  the entire view before yielding chunks in source order. Within each
  chunk, Model Data uses deterministic next-fit packing with right padding.
* A view is at most 16 MiB. A conversation has up to 64 messages. The block
  width is at most 128 tokens. An oversized example raises an error before
  packing. No answer or turn is truncated.
* Each report includes the source and artifact pins, chunk offset, record
  count, number of blocks and target count. `layout_sha256` hashes compact
  sorted UTF-8 JSON without a final newline, matching the local optimizer's
  layout digest. No message content is included in this report.
* For the [existing CPU SFT adapter](sft-v1.md), use `batch.examples`,
  `batch.layout.policy` and `batch.layout.tokenizer` only with a compatible
  model and within its stricter limits of 32 examples and 32 positions.
  Supply a disjoint validation set separately. The generation helper allows
  up to 2,048 prompt tokens. Reserve space for output before calling it.

## Integration checks

Make the selected Model Data and Model Tokenizers packages available on
the same import path. The checks exercise packing and tokenization only.

```sh
PYTHONPATH=src:../model-data/src:../model-data/packages/model-tokenizers/src python3 -B -m unittest discover -s tests/integration -p test_chat.py -v
```
