"""Print a .basalt pack's header, section table and the parts of meta the reader needs. Read-only."""
import json
import struct
import sys

HEADER = struct.Struct("<8sIIQ40s")
ENTRY = struct.Struct("<64sQQ32s16s")
HEADER_BYTES = 64 << 10

path = sys.argv[1]
with open(path, "rb") as f:
    head = f.read(HEADER_BYTES)
magic, version, n, file_bytes, _ = HEADER.unpack_from(head, 0)
print(f"magic={magic!r} version={version} sections={n} file_bytes={file_bytes}")
secs = {}
for i in range(n):
    name, off, size, digest, _ = ENTRY.unpack_from(head, HEADER.size + i * ENTRY.size)
    nm = name.rstrip(b"\0").decode()
    secs[nm] = (off, size)
    print(f"  {nm:28s} off={off} bytes={size}")


def read(name):
    off, size = secs[name]
    with open(path, "rb") as f:
        f.seek(off)
        return f.read(size)


meta = json.loads(read("meta"))
print("meta keys:", sorted(meta))
print("meta name:", meta.get("name"), "| format:", meta.get("format"), "| version:", meta.get("version"))
for k in ("sampling", "profile", "hc8", "adapter"):
    print(f"meta[{k!r}] present:", k in meta)
kv = meta.get("gguf_kv") or {}
print("sampling keys in gguf_kv:", {k: v for k, v in kv.items() if "sampling" in k})
print("general.architecture:", kv.get("general.architecture"), "| n_layers:", kv.get("general.block_count"))
print("count keys:", {k: v for k, v in kv.items() if "count" in k or "architecture" in k})
print("tensors:", len(meta.get("tensors") or {}))
lay = read("experts.layout").decode()
lines = lay.splitlines()
print("experts.layout header:", lines[0] if lines else None)
for ln in lines[1:4]:
    print("   ", ln)
