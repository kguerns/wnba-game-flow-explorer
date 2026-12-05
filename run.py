"""v1 pipeline: data preparation, baselines, and paired neural models. Real data are never substituted with synthetic data."""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path
from data_pipeline import prepare,write_json

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description='WNBA milestone data, baseline and neural experiment')
    parser.add_argument('--train-years',nargs='+',type=int,default=[2022,2023])
    parser.add_argument('--validation-year',type=int,default=2024)
    parser.add_argument('--epochs',type=int,default=12)
    parser.add_argument('--seeds',nargs='+',type=int,default=[42])
    parser.add_argument('--lambdas',nargs='+',type=float,default=[1.0])
    parser.add_argument('--aux',nargs='+',default=['margin','margin_shuffled','next','next_shuffled'])
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--baseline-only',action='store_true')
    parser.add_argument('--reuse-processed',action='store_true')
    parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args()
    if args.self_check:
        return subprocess.call([sys.executable,'-m','unittest','-v','test_pipeline'],cwd=HERE)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out=HERE/'runs'/'milestone'
    if out.exists() and any(out.iterdir()):
        archive=HERE/'runs'/'archive'/stamp;archive.parent.mkdir(parents=True,exist_ok=True)
        out.rename(archive)
    out.mkdir(parents=True,exist_ok=True)
    # A rerun is deliberate and may reuse cached data. Avoid mixing old predictions/configurations.
    write_json(out/'run_status.json',{'status':'started','arguments':vars(args)})
    try:
        checks=subprocess.run([sys.executable,'-m','unittest','-v','test_pipeline'],cwd=HERE,
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        (out/'self_check.txt').write_text(checks.stdout);print(checks.stdout,flush=True)
        if checks.returncode:raise RuntimeError('Self-check failed; see self_check.txt.')
        if args.reuse_processed:
            config=json.loads((HERE/'processed'/'config.json').read_text())
            if config['train_years']!=args.train_years or config['validation_year']!=args.validation_year:
                raise ValueError('Existing processed split differs from the requested split. Rerun without --reuse-processed.')
        else:
            if (HERE/'processed').exists():
                (HERE/'runs'/'archive').mkdir(parents=True,exist_ok=True)
                (HERE/'processed').rename(HERE/'runs'/'archive'/f'processed_previous_{stamp}')
            prepare(HERE/'data'/'raw',HERE/'processed',args.train_years,args.validation_year)
        from train import baselines,neural
        baselines(HERE/'processed',out)
        if not args.baseline_only:
            try:
                import torch
            except ImportError:
                print('PyTorch is not installed. Real baseline results are saved. '
                      'Install PyTorch and rerun with --reuse-processed for the neural comparison.',flush=True)
            else:
                neural(HERE/'processed',out,seeds=tuple(args.seeds),epochs=args.epochs,
                       lambdas=tuple(args.lambdas),device_name=args.device,aux=tuple(args.aux))
        write_json(out/'run_status.json',{'status':'completed','arguments':vars(args)})
    except Exception as exc:
        message=traceback.format_exc();print(message,flush=True)
        (out/'error.txt').write_text(message)
        write_json(out/'run_status.json',{'status':'failed','error':str(exc),'arguments':vars(args)})
        return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
