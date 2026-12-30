"""Verify the SFT formatter against caller-selected tokenizer and packing packages."""

from dataclasses import replace
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import model_data
from model_tokenizers.utf16 import UTF16Tokenizer
from model_posttraining.chat import TEMPLATE, build_sft_batch, format_prompt, iter_sft_batches


def row(name="example", user="U", answer="A"):
    return {"record_id": name, "split": "train", "messages": [
        {"role": "user", "content": user}, {"role": "assistant", "content": answer}]}


def view(*rows):
    return b"".join((json.dumps(item, sort_keys=True, ensure_ascii=False,
                                 separators=(",", ":")) + "\n").encode() for item in rows)


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = UTF16Tokenizer()
        self.options = dict(tokenizer=self.tokenizer,
                            tokenizer_sha256=sha256(self.tokenizer.artifact_bytes()).hexdigest())

    def batch(self, raw, count=1, **options):
        args = {**self.options, "packing": model_data, "expected_count": count,
                "expected_sha256": sha256(raw).hexdigest(), **options}
        return build_sft_batch(raw, **args)

    def test_exact_template_shifted_content_and_open_prompt(self):
        result = self.batch(view(row()), block_size=10)
        block, = result.layout.blocks
        self.assertEqual(block.token_ids, (6, 5, 1, 85, 3, 5, 2, 65, 3, 4))
        self.assertEqual(block.targets, (-100,) * 6 + (65,) + (-100,) * 3)
        self.assertEqual(block.token_ids[:7], format_prompt("U", **self.options))
        self.assertTrue(block.attention_mask[6][3])
        self.assertFalse(block.attention_mask[6][7])
        self.assertFalse(any(block.attention_mask[-1]))
        self.assertEqual(result.report["template"], TEMPLATE)
        self.assertEqual(result.report["tokens"], 9)
        self.assertEqual(result.report["padding"], 1)
        self.assertEqual(result.report["targets"], 1)

    def test_system_escape_unicode_and_multiturn(self):
        item = row(user="\x00😀", answer="ñ\x07")
        item["messages"].insert(0, {"role": "system", "content": "Regla"})
        item["messages"].extend(row(answer="第二")["messages"])
        result = self.batch(view(item))
        block, = result.layout.blocks
        prompt = format_prompt("\x00😀", system="Regla", **self.options)
        self.assertEqual(block.token_ids[:len(prompt)], prompt)
        self.assertEqual(block.targets[len(prompt) - 1], ord("ñ"))
        self.assertEqual(tuple(i for i in block.targets if i != -100), self.tokenizer.encode("ñ\x07第二"))
        self.assertEqual(result.report["targets"], 5)
        self.assertTrue(block.attention_mask[len(prompt) - 1][3])

    def test_exact_fit_stable_next_fit_and_segment_isolation(self):
        raw = view(row("a"), row("b", answer="B"), row("c", answer="C"))
        result = self.batch(raw, count=3, block_size=18)
        self.assertEqual(result.report, self.batch(raw, count=3, block_size=18).report)
        first, second = result.layout.blocks
        self.assertEqual(first.position_ids, tuple(range(9)) * 2)
        self.assertFalse(any(first.attention_mask[15][:9]))
        self.assertTrue(first.attention_mask[15][12])
        self.assertEqual(first.targets[8], -100)
        self.assertEqual(second.targets[6], ord("C"))
        self.assertEqual(result.report["blocks"], 2)
        self.assertEqual(result.report["padding"], 9)
        self.assertNotEqual(result.report["layout_sha256"],
                            self.batch(raw, count=3, block_size=19).report["layout_sha256"])

    def test_larger_views_chunk_and_preflight_across_boundaries(self):
        records = [row(str(i)) for i in range(250)]

        def batches():
            raw = view(*records)
            return iter_sft_batches(raw, expected_sha256=sha256(raw).hexdigest(), expected_count=250,
                                    block_size=18, packing=model_data, **self.options)

        reports = [batch.report for batch in batches()]
        self.assertEqual([r["offset"] for r in reports], [0, 128])
        self.assertEqual([r["targets"] for r in reports], [128, 122])
        self.assertEqual(sum(r["blocks"] for r in reports), 125)
        self.assertEqual(reports[0]["source_sha256"], reports[1]["source_sha256"])
        records[-1] = records[0]
        with self.assertRaisesRegex(ValueError, "duplicate training"):
            next(batches())
        records[-1] = row("249", answer="x" * 11)
        with self.assertRaisesRegex(ValueError, "exceeds block size"):
            next(batches())

    def test_size_limits_never_truncate(self):
        raw = view(row())
        for size in (True, 0, 8, 129):
            with self.subTest(size=size), self.assertRaises(ValueError):
                self.batch(raw, block_size=size)
        with self.assertRaises(ValueError):
            self.batch(raw, count=129)
        with self.assertRaises(ValueError):
            self.batch(raw, count=True)
        self.assertEqual(len(format_prompt("U", max_tokens=7, **self.options)), 7)
        for size in (0, 6, 2049, False):
            with self.assertRaises(ValueError):
                format_prompt("U", max_tokens=size, **self.options)

    def test_wrong_rows_roles_and_split(self):
        user, assistant = row()["messages"]
        system = {"role": "system", "content": "rule"}
        invalid = [row(user=" "), row(answer=""), {**row(), "split": "development"},
                   {**row(), "chosen": "unexpected"}, {**row(), "record_id": None}]
        for messages in ([assistant, user], [user], [user, system], [user, user, assistant],
                         [system, system, user, assistant], [user, assistant, user],
                         [user, dict(assistant, extra=True)]):
            invalid.append({**row(), "messages": messages})
        for item in invalid:
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.batch(view(item))
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            self.batch(view(row()).replace(b'"role":"user"', b'"role":"user","role":"assistant"'))

    def test_source_pins_count_and_tokenizer_mapping(self):
        raw = view(row())
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            self.batch(raw, count=2)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.batch(raw, expected_sha256="a" * 64)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.batch(raw, tokenizer_sha256="a" * 64)
        info = self.tokenizer.inspect()
        with patch.object(self.tokenizer, "inspect", return_value={**info, "vocab_size": 1024}):
            with self.assertRaisesRegex(ValueError, "projection"):
                self.batch(raw)
        for tokens in ((2,), (True,), (65536,), (-1,), (), (70,)):
            with patch.object(self.tokenizer, "encode", return_value=tokens):
                with self.assertRaises(ValueError):
                    self.batch(raw)
                with self.assertRaises(ValueError):
                    format_prompt("U", **self.options)

    def test_audit_catches_extra_user_target_and_changed_label(self):
        raw = view(row())
        result = self.batch(raw, block_size=10)
        block, = result.layout.blocks
        targets = list(block.targets)
        targets[2] = ord("U")
        targets[6] = -100
        bad = replace(result.layout, blocks=(replace(block, targets=tuple(targets)),))
        with patch.object(model_data, "pack_examples", return_value=bad):
            with self.assertRaisesRegex(ValueError, "audit"):
                self.batch(raw, block_size=10)
            with patch.object(model_data, "audit_layout", return_value=model_data.AuditReport(True, (), 1, 10)):
                with self.assertRaisesRegex(ValueError, "targets differ"):
                    self.batch(raw, block_size=10)
