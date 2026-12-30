"""Records, held-out split, framing and batch order. Standard library only.

Framing and windowing follow waldo's MLX worker (reference/waldo_train_worker.py,
Apache-2.0). The split and the repetition of the corpus are done by waldo's Go code,
which we have not seen: those two are our assumptions (see README.md).
"""
import json
import math
import pathlib

PAD_ID, BOS_ID, EOS_ID = 0, 1, 2
BYTE_OFFSET = 3
VOCABULARY_SIZE = 259

# From experiments/003-seed-noise/compose-long-seed42.yaml.
EVALUATION_FRACTION = 0.10
EVALUATION_MAX_BYTES = 262144


def encode(text):
    """Byte ids plus EOS. BOS is reserved but the worker never adds it."""
    return [byte + BYTE_OFFSET for byte in text.encode("utf-8")] + [EOS_ID]


def read_records(directory):
    """The "text" of every record in the *.jsonl files under directory, in path order."""
    directory = pathlib.Path(directory)
    paths = sorted(directory.rglob("*.jsonl"))
    if not paths:
        raise ValueError(f"no .jsonl files under {directory}")
    texts = []
    for path in paths:
        with open(path, encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                text = record.get("text") if isinstance(record, dict) else None
                if not isinstance(text, str) or not text:
                    raise ValueError(f'{path}:{number}: record has no "text" string')
                texts.append(text)
    return texts


def split_tail(text, fraction=EVALUATION_FRACTION, max_bytes=EVALUATION_MAX_BYTES):
    """(training text, held-out text): the last fraction of the bytes, at most max_bytes.

    A cut inside a UTF-8 character moves forward, so the tail never grows past the limit.
    """
    raw = text.encode("utf-8")
    size = min(math.ceil(len(raw) * fraction), max_bytes)
    cut = len(raw) - size
    while cut < len(raw) and raw[cut] & 0xC0 == 0x80:
        cut += 1
    if cut <= 0 or cut >= len(raw):
        raise ValueError("record is too short to split")
    return raw[:cut].decode("utf-8"), raw[cut:].decode("utf-8")


def carve_test(training_text, size, blocks=50):
    """(training text without the test blocks, test text), for experiment 141.

    The test text is `blocks` stretches spread evenly through the training text, about
    size bytes in all, each cut at line ends. One stretch would not do: the end of the
    training text opens the same play as the held-out text, so removing it takes that
    play's characters out of training.
    """
    raw = training_text.encode("utf-8")
    length = size // blocks
    stride = len(raw) // blocks
    if length <= 0 or length * 2 > stride:
        raise ValueError("test size must be above zero and under half of each stride")
    kept, test, done = [], [], 0
    for index in range(blocks):
        # From the middle of each stride, so neither end of the text is removed.
        start = raw.find(b"\n", index * stride + stride // 2) + 1
        end = raw.find(b"\n", start + length) + 1
        if not done <= start < end:
            raise ValueError("training text has too few line ends to cut test blocks")
        kept.append(raw[done:start])
        test.append(raw[start:end])
        done = end
    kept.append(raw[done:])
    return b"".join(kept).decode("utf-8"), b"".join(test).decode("utf-8")


def load_corpus(directory):
    """(training text, held-out text) for a corpus of exactly one record."""
    texts = read_records(directory)
    if len(texts) != 1:
        raise ValueError(f"expected a one-record corpus, found {len(texts)} records")
    return split_tail(texts[0])


def pad_window(tokens, sequence_length):
    """(sequence_length + 1 ids, sequence_length target mask). Position i predicts id i+1."""
    window = sequence_length + 1
    supervised = len(tokens) - 1
    return (tokens + [PAD_ID] * (window - len(tokens)),
            [1.0] * supervised + [0.0] * (sequence_length - supervised))


def evaluation_windows(text, sequence_length):
    """The whole held-out record in windows that advance by sequence_length."""
    tokens = encode(text)
    windows = []
    start = 0
    while len(tokens) - start > 1:
        windows.append(pad_window(tokens[start:start + sequence_length + 1], sequence_length))
        start += sequence_length
    return windows


def training_windows(text, sequence_length):
    """Full windows, without end, over the record repeated in order (each copy ends in EOS)."""
    record = encode(text)
    buffer = []
    while True:
        buffer.extend(record)
        start = 0
        while len(buffer) - start >= sequence_length + 1:
            yield pad_window(buffer[start:start + sequence_length + 1], sequence_length)
            start += sequence_length
        del buffer[:start]


def micro_batches(text, sequence_length, size):
    """Consecutive training windows, size at a time, in stream order (no shuffling)."""
    batch = []
    for window in training_windows(text, sequence_length):
        batch.append(window)
        if len(batch) == size:
            yield batch
            batch = []
