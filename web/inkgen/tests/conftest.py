"""The inkgen app modules (app, batch, engine, ...) import by bare name from web/inkgen."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# A stand-in for stable-diffusion.cpp's sd-cli: it records its arguments and the reference picture an edit
# hands it, then writes a small PNG where -o points (sized from -W and -H), or fails as a GPU out of memory does.
FAKE_SD_CLI = """#!{python}
import hashlib, json, struct, sys, zlib
from pathlib import Path
args = sys.argv[1:]
reference = Path(args[args.index("-r") + 1]).read_bytes() if "-r" in args else None
Path({record!r}).write_text(json.dumps({{"args": args,
    "reference_sha256": hashlib.sha256(reference).hexdigest() if reference else None}}))
sys.stderr.buffer.write({stderr!r})
if {fail!r}:
    print("ggml_cuda_init: out of memory", file=sys.stderr)
    sys.exit(3)
out = Path(args[args.index("-o") + 1])
if {png!r} is not None:
    out.write_bytes({png!r})
    sys.exit(0)
width, height = int(args[args.index("-W") + 1]) // 16, int(args[args.index("-H") + 1]) // 16
chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
rows = b"".join(b"\\x00" + b"\\xff" * 3 * width for _ in range(height))
header = chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
png = b"\\x89PNG\\r\\n\\x1a\\n" + header + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
out.write_bytes(png)
"""


@pytest.fixture
def klein_install(tmp_path):
    """Build a klein setup on the stand-in sd-cli: `klein_install(fail=False)` -> (Klein, record file)."""
    import klein

    def install(*, fail: bool = False, stderr: bytes = b"", png: bytes | None = None):
        record = tmp_path / "argv.json"
        cli = tmp_path / "sd-cli"
        cli.write_text(FAKE_SD_CLI.format(python=sys.executable, record=str(record), fail=fail,
                                          stderr=stderr, png=png))
        cli.chmod(0o755)
        models = tmp_path / "models"
        models.mkdir(exist_ok=True)
        for name in klein.WEIGHTS.values():
            (models / name).write_bytes(b"weights")
        return klein.Klein(cli, models), record

    return install
