import subprocess
from pathlib import Path

REPO = Path(__file__).parents[2]


def test_guard_rejects_every_safety_override_surface():
    guard = REPO / "scripts" / "lib" / "estop_guard.sh"
    for argument in (
        "--no-estop",
        "--estop",
        "--estop=/tmp/fake",
    ):
        result = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; estop_guard::reject_overrides "$2"',
                "bash",
                str(guard),
                argument,
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 2, argument
    safe = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1"; estop_guard::reject_overrides --ff-gain 0.1',
            "bash",
            str(guard),
        ]
    )
    assert safe.returncode == 0


