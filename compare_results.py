"""Compare two saved masks: python compare_results.py result_a result_b."""

import argparse
import json

from data_io.results import compare_results


def main():
    parser = argparse.ArgumentParser(description="Compare same-sample pipeline outputs")
    parser.add_argument("first", help="first results/<sample>/<run> directory")
    parser.add_argument("second", help="second results/<sample>/<run> directory")
    args = parser.parse_args()
    try:
        result = compare_results(args.first, args.second)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
