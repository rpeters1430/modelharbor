"""Read an LLM's shape from the start of its GGUF file, to estimate the memory its context needs.

A GGUF file starts with key/value metadata (architecture, layer and attention-head counts) before the
tensors, so the first couple of megabytes are enough; the rest of the file is never downloaded. The
architecture keys come before the tokenizer's large arrays, so a truncated read still finds them."""
import struct
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

HEADER_BYTES = 2 * 1024 * 1024
CACHE_TTL = 24 * 3600
_cache = {}

# GGUF value types: struct format and size of the fixed-size ones; 8 is a string, 9 an array.
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9
WANTED = ("block_count", "context_length", "embedding_length", "attention.head_count", "attention.head_count_kv",
          "attention.key_length", "attention.value_length", "attention.sliding_window", "expert_count",
          # Layers that don't keep the whole context: sliding-window layers (Gemma) and recurrent ones (Qwen's
          # hybrid models). Both flags are one bool per layer.
          "attention.sliding_window_pattern", "attention.key_length_swa", "attention.value_length_swa",
          "attention.recurrent_layers", "full_attention_interval",
          "ssm.state_size", "ssm.inner_size", "ssm.conv_kernel", "ssm.group_count")


class _Truncated(Exception):
    pass


class _Reader:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def take(self, n):
        if self.pos + n > len(self.data):
            raise _Truncated
        chunk = self.data[self.pos:self.pos + n]
        self.pos += n
        return chunk

    def unpack(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        return self.take(self.unpack("<Q")).decode("utf-8", "replace")

    def value(self, kind, keep=True):
        if kind in _SCALARS:
            return self.unpack(_SCALARS[kind])
        if kind == STRING:
            return self.string()
        if kind == ARRAY:
            item, count = self.unpack("<I"), self.unpack("<Q")
            if item in _SCALARS and not keep:  # skip large numeric arrays without decoding them
                self.take(struct.calcsize(_SCALARS[item]) * count)
                return None
            values = [self.value(item, keep) for _ in range(count)]
            return values if keep else None
        raise ValueError(f"Unknown GGUF value type {kind}")


def parse_header(data):
    """{"architecture", "block_count", "attention.head_count_kv", ...} from the start of a GGUF file.
    Returns what it found before the data ran out; None if it isn't a GGUF."""
    reader = _Reader(data)
    try:
        if reader.take(4) != b"GGUF":
            return None
        if reader.unpack("<I") < 2:
            return None  # version 1 used 32-bit counts; long obsolete
        reader.unpack("<Q")  # tensor count
        count = reader.unpack("<Q")
    except _Truncated:
        return None
    meta, arch = {}, None
    try:
        for _ in range(count):
            key = reader.string()
            kind = reader.unpack("<I")
            short = key.split(".", 1)[1] if arch and key.startswith(arch + ".") else None
            keep = key == "general.architecture" or short in WANTED
            value = reader.value(kind, keep)
            if key == "general.architecture":
                arch = meta["architecture"] = str(value)
            elif short in WANTED:
                meta[short] = value
    except (_Truncated, ValueError, UnicodeDecodeError, struct.error):
        pass
    return meta or None


def _per_layer(value, layers):
    """A head count is one number, or a list with one per layer (models that vary it by layer)."""
    if isinstance(value, list):
        return [int(v or 0) for v in value[:layers]] + [0] * max(0, layers - len(value))
    return [int(value or 0)] * layers


def _layer_kinds(meta, layers):
    """'full', 'window' or 'recurrent' for each layer. Only what the header says is trusted: a layer is
    counted as keeping the whole context unless a per-layer flag (or Qwen's full_attention_interval on a
    model with recurrent state) says otherwise, so an unknown layout errs on the side of more memory."""
    kinds = ["full"] * layers
    window = meta.get("attention.sliding_window")
    pattern = meta.get("attention.sliding_window_pattern")
    if window and isinstance(pattern, list):  # True = sliding-window layer
        kinds = ["window" if i < len(pattern) and pattern[i] else k for i, k in enumerate(kinds)]
    recurrent = meta.get("attention.recurrent_layers")
    interval = meta.get("full_attention_interval")
    if isinstance(recurrent, list):  # True = recurrent layer (no KV cache)
        kinds = ["recurrent" if i < len(recurrent) and recurrent[i] else k for i, k in enumerate(kinds)]
    elif interval and meta.get("ssm.state_size"):  # every interval-th layer is full attention
        kinds = [k if (i + 1) % int(interval) == 0 else "recurrent" for i, k in enumerate(kinds)]
    return kinds


def _shape(meta):
    """(layers, kv heads per layer, key length, value length) or None when the header lacks them."""
    try:
        layers, heads = int(meta["block_count"]), meta["attention.head_count"]
        width = int(meta["embedding_length"])
    except (KeyError, TypeError, ValueError):
        return None
    head_counts = _per_layer(heads, layers)
    first = next((h for h in head_counts if h), 0)
    if not layers or not first:
        return None
    key_len = int(meta.get("attention.key_length") or width // first)
    value_len = int(meta.get("attention.value_length") or key_len)
    return layers, _per_layer(meta.get("attention.head_count_kv", heads), layers), key_len, value_len


def kv_bytes_per_token(meta):
    """Bytes of f16 K and V cache one token of context takes in the layers that keep the whole context,
    or None if the header lacks the numbers. Sliding-window and recurrent layers don't grow with the
    context: kv_fixed_bytes counts them."""
    shape = _shape(meta)
    if not shape:
        return None
    layers, kv_heads, key_len, value_len = shape
    kinds = _layer_kinds(meta, layers)
    return sum(kv * (key_len + value_len) * 2 for kv, kind in zip(kv_heads, kinds) if kind == "full")


def kv_fixed_bytes(meta):
    """Bytes the layers that don't keep the whole context take whatever its length: a sliding-window
    layer's cache of its window (f16), and a recurrent layer's state (f32). None without the shape."""
    shape = _shape(meta)
    if not shape:
        return None
    layers, kv_heads, key_len, value_len = shape
    kinds = _layer_kinds(meta, layers)
    window = int(meta.get("attention.sliding_window") or 0)
    key_swa = int(meta.get("attention.key_length_swa") or key_len)
    value_swa = int(meta.get("attention.value_length_swa") or key_swa)
    total = sum(kv * (key_swa + value_swa) * 2 * window for kv, kind in zip(kv_heads, kinds) if kind == "window")
    inner, state = int(meta.get("ssm.inner_size") or 0), int(meta.get("ssm.state_size") or 0)
    if inner and state:
        conv = (int(meta.get("ssm.conv_kernel") or 4) - 1) * (inner + 2 * int(meta.get("ssm.group_count") or 1) * state)
        total += kinds.count("recurrent") * (inner * state + conv) * 4
    return total


def summary(meta):
    """What the dashboard shows and the fit uses: architecture, trained context, KV bytes per token."""
    if not meta:
        return None
    return {"architecture": meta.get("architecture"), "context_length": meta.get("context_length"),
            "layers": meta.get("block_count"), "experts": meta.get("expert_count"),
            "kv_bytes_per_token": kv_bytes_per_token(meta), "kv_fixed_bytes": kv_fixed_bytes(meta)}


def fetch_range(url, size=HEADER_BYTES):
    """The first size bytes of a file. Hugging Face honours Range; a server that ignores it is cut off."""
    request = Request(url, headers={"Range": f"bytes=0-{size - 1}", "User-Agent": "ModelHarbor/0.4 (gguf header)"})
    with urlopen(request, timeout=20) as response:
        return response.read(size)


def read_header(repo, path, get=None):
    """summary() for a GGUF file in a Hugging Face repository, cached for a day; None when unreadable."""
    key = (repo, path)
    cached = _cache.get(key)
    if cached and time.monotonic() - cached[0] < CACHE_TTL:
        return cached[1]
    url = "https://huggingface.co/" + quote(repo, safe="/") + "/resolve/main/" + quote(path, safe="/")
    try:
        result = summary(parse_header((get or fetch_range)(url)))
    except (OSError, ValueError):
        result = None
    _cache[key] = (time.monotonic(), result)
    return result
