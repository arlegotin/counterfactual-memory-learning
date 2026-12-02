import argparse
import json
from pathlib import Path

from .config import load_config
from .environment import probe
from .records import render_report, run_smoke
from .study import run_headroom


def main():
    parser = argparse.ArgumentParser(prog="cml")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("probe","pilot","headroom","direct","report"):
        command = commands.add_parser(name)
        command.add_argument("--out",type=Path,required=True)
        if name in {"pilot","headroom"}:
            command.add_argument("--config",type=Path,required=True)
        if name=="report":
            command.add_argument("--input",type=Path,required=True)
        if name=="pilot":
            command.add_argument("--methods",nargs="+",default=["trace_pg"])
            command.add_argument("--resume",action="store_true")
        if name=="headroom":
            command.add_argument("--cap-seconds",type=float,default=7200)
    args = parser.parse_args()
    if args.command=="probe":
        print(json.dumps(probe(args.out),indent=2))
    elif args.command=="report":
        print(render_report(args.input,args.out))
    elif args.command=="direct":
        from .direct import run_direct

        run = run_direct(args.out)
        print(f"Completed {run['replicates']} paired runs in {run['elapsed_seconds']:.1f} seconds")
    elif args.command=="headroom":
        run=run_headroom(load_config(args.config),args.out,args.cap_seconds)
        print("\n".join(run["summary"]))
    else:
        cfg=load_config(args.config)
        for method in args.methods:
            out=args.out if len(args.methods)==1 else args.out/method
            run=run_smoke(cfg,out,method=method,resume=args.resume)
            print(f"{method} completed {run['updates']} updates in {out}")


if __name__ == "__main__":
    main()
