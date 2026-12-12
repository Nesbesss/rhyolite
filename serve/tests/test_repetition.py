"""Sampler-502 safeguards work on the current output only."""
import unittest

from serve.engine.repetition import RepeatedBlock, repeated_prose


def feed(pieces, *, minimum=256, prefix=(), prose=False):
    ids = list(prefix)
    check = RepeatedBlock(minimum)
    for t, piece in pieces:
        ids.append(t)
        lag = check.observe(ids, piece, prose=prose)
        if lag:
            return check.count, lag
    return 0, 0


class RepetitionTest(unittest.TestCase):
    def test_exact_paragraph_cycle_ignores_prefix_and_needs_enough_history(self):
        paragraph = [(i, "x") for i in range(51)]
        prefix = list(range(51)) * 100
        self.assertEqual(feed(paragraph * 6, prefix=prefix), (0, 0))
        self.assertEqual(feed(paragraph * 7, prefix=prefix), (312, 51))
        self.assertEqual(feed(paragraph * 7, minimum=512), (0, 0))

    def test_fenced_example_is_untouched_even_when_the_fence_is_split(self):
        fence = [(1, "`"), (2, "``")]
        paragraph = [(i, "x") for i in range(51)]
        self.assertEqual(feed(fence + paragraph * 80 + fence), (0, 0))
        # A recurring plan alternating prose and complete code blocks is eligible.
        self.assertNotEqual(feed((paragraph + fence + paragraph + fence) * 8)[1], 0)

    def test_recurring_plan_with_small_changes_needs_multiple_earlier_copies(self):
        # A different number in each pass prevents a single exact short period.
        passes = [[(i, "x") for i in range(736)] + [(5000 + j, "n")] for j in range(5)]
        self.assertEqual(feed(passes[0] + passes[1]), (0, 0))
        end, lag = feed(sum(passes, []))
        self.assertEqual(lag, -1)
        self.assertTrue(1474 < end < 2300)
        self.assertEqual(feed(sum(passes, []), prose=True), (0, 0))

    def test_long_nonrepeating_text_has_bounded_history(self):
        ids = []
        check = RepeatedBlock(256)
        for i in range(40000):
            ids.append(i)
            self.assertEqual(check.observe(ids, "x"), 0)
        self.assertLessEqual(len(check.history), 65536)

    def test_three_matching_paragraphs_must_all_belong_to_this_answer(self):
        plan = [(i, "." if i == 50 else "x") for i in range(51)]
        prefix = list(range(51)) * 100
        self.assertEqual(feed(plan * 2, prefix=prefix, prose=True), (0, 0))
        self.assertEqual(feed(plan * 3, prefix=prefix, prose=True), (153, 51))
        self.assertEqual(feed(plan * 3, minimum=1024, prose=True), (0, 0))

    def test_visible_refrains_need_more_evidence_and_exclude_code_comments(self):
        class Decoder:
            text = "The desktop program should create exactly one operating window on the main computer screen.\n"

            def decode(self, tokens):
                return self.text

        decoder = Decoder()
        ids = list(range(51)) * 4
        self.assertFalse(repeated_prose(ids, 51, decoder, 153))  # earlier ids belong to another block
        self.assertTrue(repeated_prose(ids, 51, decoder, 204))
        decoder.text += "Then show its contents.\n"
        self.assertTrue(repeated_prose(ids, 51, decoder, 153))
        for marker in ("// ", "/* ", "# ", "- ", "* ", "+ "):
            with self.subTest(marker=marker):
                decoder.text = marker + Decoder.text
                self.assertFalse(repeated_prose(ids, 51, decoder, 204))

    def test_structured_text_is_not_prose(self):
        ids = list(range(64))
        class Decoder:
            @staticmethod
            def decode(tokens):
                return '{"value":"render every pixel from memory into an opaque window so the user sees it."}\n'
        self.assertFalse(repeated_prose(ids, 64, Decoder(), len(ids)))
