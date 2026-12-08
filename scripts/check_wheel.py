"""Build offline, install to a fresh directory and audit outside the source tree."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/wheel_check"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=destination)).resolve()
    if not run.is_relative_to(destination):
        raise ValueError("Unexpected installation directory")
    wheels, installed, empty = run/"wheels", run/"installed", run/"empty"
    for path in (wheels, installed, empty):
        path.mkdir()
    env = os.environ.copy()
    env.update(PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONUTF8="1")

    def execute(command, cwd):
        result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True)
        with (run/"commands.log").open("a", encoding="utf-8") as log:
            log.write(result.stdout+result.stderr)
        if result.returncode:
            raise RuntimeError(f"Wheel check failed; see {run/'commands.log'}")

    execute([sys.executable, "-m", "pip", "wheel", "--no-index", "--no-deps", "--no-build-isolation", "-w", str(wheels), str(root)], root)
    wheel, = wheels.glob("*.whl")
    execute([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--target", str(installed), str(wheel)], empty)
    code = """import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import opentwin
from opentwin.verify_release import audit
location=Path(opentwin.__file__).resolve()
if not location.is_relative_to(Path(sys.argv[1]).resolve()):
    raise RuntimeError('Imported source checkout instead of installed wheel')
result=audit(Path(sys.argv[2]))
result['installed_wheel_verified']=True
Path(sys.argv[3]).write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
"""
    report = destination/"verification.json"
    execute([sys.executable, "-I", "-c", code, str(installed), str(root), str(report)], empty)
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
