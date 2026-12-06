"""Run a reviewed command matrix through native argv arrays, without a shell."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def planned_commands(matrix_arguments, *, run=None):
    run = run or subprocess.run
    result = run([sys.executable, "-m", "src.matrix", *matrix_arguments,
                  "--format", "json"], cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, result.args,
                                            output=result.stdout, stderr=result.stderr)
    commands = json.loads(result.stdout)
    if (not isinstance(commands, list)
            or any(not isinstance(command, list) or not command
                   or any(not isinstance(arg, str) for arg in command)
                   for command in commands)):
        raise ValueError("matrix JSON must be a list of nonempty string argv arrays")
    return commands


def execute_matrix(matrix_arguments, *, run=None, emit=print):
    run = run or subprocess.run
    commands = planned_commands(matrix_arguments, run=run)
    if not commands:
        raise ValueError("matrix contains no commands")
    for index, command in enumerate(commands, 1):
        emit(json.dumps({"job": index, "argv": command}, ensure_ascii=False), flush=True)
        result = run(command, cwd=ROOT, check=False)
        if result.returncode:
            return result.returncode
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true",
                        help="execute matrix commands; each job must carry its own approval and ledger guards")
    parser.add_argument("matrix_arguments", nargs=argparse.REMAINDER,
                        help="arguments passed to src.matrix after --")
    args = parser.parse_args()
    if not args.execute:
        parser.error("--execute is required; use src.matrix directly to print commands without running them")
    matrix_arguments = args.matrix_arguments
    if matrix_arguments[:1] == ["--"]:
        matrix_arguments = matrix_arguments[1:]
    try:
        return execute_matrix(matrix_arguments)
    except (ValueError, json.JSONDecodeError, subprocess.CalledProcessError) as exc:
        print(f"matrix runner failed before/while executing: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
