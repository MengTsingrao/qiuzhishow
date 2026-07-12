#/bin/bash
export PYTHONUNBUFFERED=1
export CUDA_LAUNCH_BLOCKING=1   # optional, if you suspect CUDA
ulimit -c unlimited
python run_debug.py --config=mappo --env-config=gymma with env_args.time_limit=500 env_args.key="custom_env:r-bsd_hik-4agnormal-v2" > agvlog4.txt 2>&1 &
