"""Last resort for repetition that survives the 502 sampler's native fallback."""
from array import array


class RepeatedBlock:
    """One output channel. Use the existing reply ids, never the prompt or other slots."""

    def __init__(self, minimum: int):
        self.minimum = max(minimum, 64)
        self.count = 0
        self.fenced = False
        self.ticks = ""
        self.history = bytearray()
        self.once = self.twice = self.code = 0

    def _recurring(self, ids: list[int]) -> bool:
        # A long plan may repeat several paragraphs with small edits. Consult
        # only this block's recent tokens, including matches at arbitrary offsets.
        chunk = array("i", ids[-16:]).tobytes()
        last = self.history.rfind(chunk)
        earlier = self.history.rfind(chunk, 0, last) if last >= 0 else -1
        self.history.extend(chunk)
        if len(self.history) >= 65536:
            del self.history[:32768]
        # One bit per disjoint 16-token span in the most recent 512 tokens.
        self.once = ((self.once << 1) | (last >= 0 and last % 4 == 0)) & 0xFFFFFFFF
        self.twice = ((self.twice << 1) | (earlier >= 0 and earlier % 4 == 0)) & self.once
        self.code = ((self.code << 1) | self.fenced) & 0xFFFFFFFF
        return (self.count >= max(768, 3 * self.minimum) and self.once.bit_count() >= 28
                and self.twice.bit_count() >= 24 and (self.once & ~self.code).bit_count() >= 6)

    def observe(self, ids: list[int], piece: str, *, prose=False) -> int:
        """Return the exact period, -1 for a recurring plan, or 0 to continue."""
        self.count += 1
        # A fence can be split across tokenizer pieces. Do not interrupt inside
        # a code sample. Repeating a whole fenced block still qualifies outside it.
        if self.ticks or "`" in piece:
            text = self.ticks + piece
            if text.count("```") % 2:
                self.fenced = not self.fenced
            self.ticks = "`" * ((len(text) - len(text.rstrip("`"))) % 3)
        recurring = not prose and self.count % 16 == 0 and self._recurring(ids)
        # For a visible answer act only at a natural boundary, never mid-sentence.
        if self.fenced or self.ticks:
            return 0
        if prose:
            if not piece.endswith((".", "!", "?", "\n")):
                return 0
            # Paragraphs must also pass the prose checks below. Three full
            # copies are enough for a multi-sentence plan. Keep a floor of
            # 64 consecutive matching tokens even for a short paragraph.
            start, copies, minimum = 24, 3, max(64, self.minimum // 4)
        else:
            if self.count <= self.minimum or self.count % 8:
                return 0
            start, copies, minimum = 2, 4, self.minimum
        # Only the current block can contribute evidence. Compare exact ids,
        # including the previous copy, never text hashes or the prompt.
        for lag in range(start, min(self.count // copies, self.count - minimum, 512) + 1):
            if ids[-1] != ids[-1 - lag] or ids[-8] != ids[-8 - lag]:
                continue
            match = max(minimum, (copies - 1) * lag)
            if ids[-match:] == ids[-match - lag:-lag]:
                return lag
        return -1 if recurring else 0


def repeated_prose(ids: list[int], lag: int, tokenizer, count: int) -> bool:
    """Only paragraph loops, excluding lists of tokens, code, tables and structured data."""
    if lag < 24 or len(set(ids[-lag:])) < 16:
        return False
    block = tokenizer.decode(ids[-lag:])
    if "\n" not in block or any(ch in block for ch in "`{}<>|"):
        return False
    if any(line.lstrip().startswith(("//", "#", "/*", "* ", "- ", "+ ")) for line in block.splitlines()):
        return False
    words = {word.lower() for word in block.split() if word.isalpha()}
    sentences = sum(word.endswith((".", "!", "?")) for word in block.split())
    if len(words) < 12 or not sentences:
        return False
    if sentences >= 2:
        return True
    # A shorter refrain needs a fourth copy in the same contiguous answer.
    return count >= 4 * lag and ids[-4 * lag:-3 * lag] == ids[-lag:]
