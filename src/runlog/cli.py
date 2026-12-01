"""
runlog dashboard [LOGDIR]                 open the marimo dashboard on a directory of runs
runlog convert-legacy FILE... --out DIR   convert logs of the previous logger
"""
import argparse
import os
import subprocess
import sys

DASHBOARD_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.py")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="runlog")
    commands = parser.add_subparsers(dest="command", required=True)

    dashboard = commands.add_parser("dashboard", help="open the marimo dashboard")
    dashboard.add_argument("logdir", nargs="?", default="runs", help="directory containing the runs (default: runs)")
    dashboard.add_argument("--edit", action="store_true", help="open the notebook in marimo's editor to customise it")
    dashboard.add_argument("--port", type=int, default=None)

    convert = commands.add_parser("convert-legacy", help="convert logs of the previous logger into runs")
    convert.add_argument("files", nargs="+")
    convert.add_argument("--out", required=True, help="directory where the converted runs are written")
    convert.add_argument("--overwrite", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "dashboard":
        command = [sys.executable, "-m", "marimo", "edit" if args.edit else "run", DASHBOARD_PATH]
        if args.port is not None:
            command += ["--port", str(args.port)]
        command += ["--", "--logdir", os.path.abspath(args.logdir)]
        return subprocess.call(command)

    from runlog.legacy import convert_legacy_log

    for path in args.files:
        run_dir, failed = convert_legacy_log(path, args.out, overwrite=args.overwrite)
        print(f"{path} -> {run_dir}" + (f" ({failed} lines could not be parsed)" if failed else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
