"""Read EFORT base-frame TCP once without enabling API control or moving."""
import argparse
import ipaddress
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot.efort import EfortConnection, read_tcp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", required=True, type=ipaddress.IPv4Address)
    parser.add_argument("--sdk-dir", required=True, type=Path)
    args = parser.parse_args()
    robot = EfortConnection()
    try:
        robot.open(str(args.ip), args.sdk_dir)
        result = robot.read()
    finally:
        robot.close()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"TCP read failed: {exc}", file=sys.stderr)
        sys.exit(1)
