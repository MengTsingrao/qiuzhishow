# AGV

## Installing Dependencies & Developing

To install the dependencies for the codebase, clone this repo and run:

```sh
pip install -r requirements.txt
```

RWARE:

```sh
# train
python src/main.py --config=mappo --env-config=gymma with env_args.time_limit=1000 env_args.key="custom_env:r-bsd_hik-2agnormal-v2"

python run_debug.py --config=mappo --env-config=gymma with env_args.time_limit=500 env_args.key="r-bsd_hik-10agnormal-v2" use_cuda=False

conda activate pytorch-rl && \
python run_debug.py --config=mappo --env-config=gymma with env_args.time_limit=500 env_args.key="custom_env:r-bsd_hik-4agnormal-v2" use_cuda=False

# test
python src/main.py --config=mappo --env-config=gymma with env_args.time_limit=1000 env_args.key="custom_env:r-bsd_hik-2agnormal-v2" checkpoint_path="results/models/mappo_seed991486068_custom_env:r-bsd_hik-2agnormal-v2_2025-12-09 22:16:59.099888" evaluate=True render=True batch_size_run=1

conda activate pytorch-rl && python src/main.py --config=mappo --env-config=gymma with env_args.time_limit=1000 env_args.key="custom_env:r-bsd_hik-2agnormal-v2" checkpoint_path="results/models/mappo_seed991486068_custom_env:r-bsd_hik-2agnormal-v2_2025-12-09 22:16:59.099888" evaluate=True render=True batch_size_run=1 use_cuda=False

```

## Deploying

==！！！部署服务代码都写在src/service.py中，请在此文件中调试修改==

1.启动程序

```bash

 uvicorn src.service:app --host 0.0.0.0 --port 8000 --workers 1
```

2.安装postman接口调试
![alt text](images/image.png)
