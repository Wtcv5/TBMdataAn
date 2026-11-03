"""Rebuild latest task into an isolated directory; archived evidence stays intact.

Explicit stages avoid silently starting hundreds of fits. Raw inputs are restored
separately with restore_raw_data.py; existing audited source metadata is tracked.
"""
import argparse
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',required=True,type=Path)
    p.add_argument('--stage',required=True,choices=['capacity','prepare','train','verify','plots'])
    p.add_argument('--capacity-dir',type=Path,help='Reuse an already rebuilt capacity directory')
    args=p.parse_args();run=args.run_root.resolve();run.mkdir(parents=True,exist_ok=True)
    capacity=args.capacity_dir.resolve() if args.capacity_dir else run/'data_capacity_v1'
    task=run/'twin56_regime_v1'
    if run==ROOT/'analysis/outputs' or task==ROOT/'analysis/outputs/twin56_regime_v1':
        raise ValueError('Choose an isolated run root, not the archived outputs directory')
    if args.stage=='capacity':
        import audit_data_capacity as a
        import audit_capacity_coldstart as c
        import verify_data_capacity as v
        a.DEST=capacity;c.DEST=capacity;v.DEST=capacity
        a.inventory();a.build_windows();a.pair_feasibility();a.report();c.main();v.main()
    elif args.stage in ['prepare','train']:
        import torch
        from threadpoolctl import threadpool_limits
        import twin56_experiment as task_module
        task_module.DEST=task;task_module.CAP=capacity;torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            (task_module.prepare if args.stage=='prepare' else task_module.train)()
    elif args.stage=='verify':
        import torch
        from threadpoolctl import threadpool_limits
        import verify_twin56_experiment as v
        v.DEST=task;v.CAP=capacity;torch.set_num_threads(2)
        with threadpool_limits(limits=2):v.main()
    else:
        import plot_twin56_experiment as plot
        plot.DEST=task;plot.main()


if __name__=='__main__':main()
