"""Export the committed release worktree to a new local directory."""

import argparse
from pathlib import Path
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the committed source tree")
    output = parser.parse_args().output.resolve()
    if output.is_relative_to(ROOT):
        parser.error("Choose a destination outside the source worktree")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", "-z", commit], cwd=ROOT)
    expected = {path.decode() for path in paths.split(b"\0") if path}
    output.mkdir(parents=True, exist_ok=False)
    with subprocess.Popen(["git", "archive", "--format=tar", commit], cwd=ROOT,
                          stdout=subprocess.PIPE) as archive:
        with tarfile.open(fileobj=archive.stdout, mode="r|") as tar:
            pending = expected.copy()
            for member in tar:
                if member.isdir():
                    continue
                if not member.isfile() or member.name not in pending:
                    raise ValueError(f"Unexpected archive member: {member.name}")
                pending.remove(member.name)
                target = output / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("wb") as file, tar.extractfile(member) as entry:
                    file.write(entry.read())
                target.chmod(member.mode & 0o777)
        # Read the remaining tar padding before waiting for the subprocess.
        archive.communicate()
        if archive.returncode:
            raise RuntimeError("git archive failed")
        if pending:
            raise RuntimeError(f"Incomplete source archive: {sorted(pending)}")
    (output / "REVISION").write_text(commit + "\n")
    (output / "SOURCE_FILES").write_text("\n".join(sorted(expected)) + "\n")
    print(f"Exported {len(expected)} tracked files at {commit} to {output}")


if __name__ == "__main__":
    main()
