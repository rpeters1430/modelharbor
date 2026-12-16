"""Read lightweight metadata (architecture, max context length, thinking support) from a local GGUF file.

Uses a read-only memory map to skip large tokenizer arrays without loading the model into RAM, so even
multi-gigabyte GGUF files are inspected in a few milliseconds with standard library code only."""
import mmap
import re
import struct
from pathlib import Path

# Keep in sync with backend/app/llm_capabilities.py THINKING_TEMPLATE.
THINKING_TEMPLATE = re.compile(r"<think>|enable_thinking|reasoning_content|reasoning_effort|<\|channel\|>|\[THINK\]", re.I)

_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_SCALAR_FMTS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9
# Safety cap so a malformed file cannot cause an unbounded loop.
MAX_KV_ENTRIES = 10_000
MAX_STRING_BYTES = 2 * 1024 * 1024


class _Truncated(Exception):
    pass


class _BufReader:
    def __init__(self, buf):
        self.buf = buf
        self.size = len(buf)
        self.pos = 0

    def take(self, n):
        if n < 0 or self.pos + n > self.size:
            raise _Truncated
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def skip(self, n):
        if n < 0 or self.pos + n > self.size:
            raise _Truncated
        self.pos += n

    def unpack(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self, keep=True):
        length = self.unpack("<Q")
        if not keep:
            self.skip(length)
            return None
        if length > MAX_STRING_BYTES:
            self.skip(length)
            return None
        return bytes(self.take(length)).decode("utf-8", "replace")

    def value(self, kind, keep=True):
        if kind in _SCALAR_SIZES:
            if not keep:
                self.skip(_SCALAR_SIZES[kind])
                return None
            return self.unpack(_SCALAR_FMTS[kind])
        if kind == STRING:
            return self.string(keep)
        if kind == ARRAY:
            item, count = self.unpack("<I"), self.unpack("<Q")
            if item in _SCALAR_SIZES:
                if not keep:
                    self.skip(_SCALAR_SIZES[item] * count)
                    return None
                return [self.unpack(_SCALAR_FMTS[item]) for _ in range(count)]
            if item == STRING:
                if not keep:
                    for _ in range(count):
                        self.skip(self.unpack("<Q"))
                    return None
                return [self.string(True) for _ in range(count)]
            values = [self.value(item, keep) for _ in range(count)]
            return values if keep else None
        raise ValueError(f"Unknown GGUF value type {kind}")


def parse_local_gguf(buf):
    """Extract {architecture, max_context_length, thinking_supported} from GGUF header bytes or mmap."""
    reader = _BufReader(buf)
    try:
        if bytes(reader.take(4)) != b"GGUF":
            return {}
        if reader.unpack("<I") < 2:
            return {}
        reader.unpack("<Q")  # tensor count
        kv_count = min(reader.unpack("<Q"), MAX_KV_ENTRIES)
    except (_Truncated, struct.error):
        return {}

    arch = None
    max_ctx = None
    template = None
    try:
        for _ in range(kv_count):
            key = reader.string(True)
            if key is None:
                return {}
            kind = reader.unpack("<I")
            want_ctx = bool(arch and key == f"{arch}.context_length")
            keep = key in ("general.architecture", "tokenizer.chat_template") or want_ctx
            val = reader.value(kind, keep)
            if key == "general.architecture" and isinstance(val, str):
                arch = val
            elif want_ctx and isinstance(val, int) and not isinstance(val, bool) and val > 0:
                max_ctx = val
            elif key == "tokenizer.chat_template" and isinstance(val, str):
                template = val
            if arch and max_ctx is not None and template is not None:
                break
    except (_Truncated, ValueError, UnicodeDecodeError, struct.error):
        pass

    result = {}
    if arch:
        result["architecture"] = arch
    if max_ctx is not None:
        result["max_context_length"] = max_ctx
    if template is not None:
        result["thinking_supported"] = bool(THINKING_TEMPLATE.search(template))
    return result


def read_local_gguf(path):
    """Read metadata from a local GGUF file on disk. Returns {} if unreadable or not a valid GGUF."""
    p = Path(path)
    try:
        size = p.stat().st_size
        if size < 24:
            return {}
        with p.open("rb") as f:
            try:
                with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                    return parse_local_gguf(mm)
            except (OSError, ValueError):
                return parse_local_gguf(f.read(min(size, 16 * 1024 * 1024)))
    except OSError:
        return {}
