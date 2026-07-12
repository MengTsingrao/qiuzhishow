{
  "tasks": [
    {
      "shelf_id": 125,
      "goal_id": 3
    }
  ]
}
用户请求
   ↓
main_real.py:predict()
   ↓
env.add_external_tasks()  ← 导入自原项目envs模块
   ↓
env.assign_task()
   ↓
env._assign_task_deploy()  ← 在gymma.py中
   ↓
self.astar.plan_one_stage()  ← 调用A*算法
self.astar.plan_two_stage()  ← 调用A*算法
   ↓
agent_obj.set_astar_path()  ← 设置参考路径
   ↓
mac.select_actions()  ← MAPPO模型决策
   ↓
env.step()  ← 执行动作
   ↓
返回轨迹


# AGV任务调度API - 真实模型版本

基于MAPPO真实模型的AGV自动导引车任务调度服务。

## 与模拟版本的区别

| 特性 | 模拟版本 (main.py) | 真实模型版本 (main_real.py) |
|------|-------------------|------------------------|
| 模型类型 | 模拟路径生成算法 | MAPPO强化学习模型 |
| 端口号 | 8000 | 8001 |
| 启动速度 | 快速启动 | 需要加载模型，较慢 |
| 热重载 | 支持 | 不支持 |
| 依赖 | 仅FastAPI | 完整的PyTorch+RL依赖 |
| 路径规划 | 简单直线规划 | 基于学习的智能规划 |

## 快速开始

### 前置条件

1. **确保原项目结构完整**:
```
AGV-main2617/
├── AGV-main/
│   ├── src/                    # 源代码目录
│   │   ├── config/             # 配置文件
│   │   ├── controllers/        # 控制器
│   │   ├── envs/              # 环境
│   │   ├── learners/          # 学习器
│   │   └── ...                # 其他模块
│   └── results/models/        # 模型文件目录
└── fastapi_test/              # 当前目录
```

2. **确保模型文件存在**:
模型路径: `AGV-main/results/models/mappo_seed991486068_custom_env:r-bsd_hik-2agnormal-v2_2025-12-09 22:16:59.099888`

3. **安装依赖**:
```bash
cd /root/AGV-main2617/fastapi_test
pip install -r requirements.txt
```

### 启动服务

```bash
# 方式1: 使用启动脚本
python run_real.py

# 方式2: 直接运行
python main_real.py

# 方式3: 使用uvicorn
uvicorn main_real:app --host 0.0.0.0 --port 8001
```

**注意**: 首次启动需要加载模型，可能需要30-60秒时间。

### 访问API文档

打开浏览器访问: http://localhost:8001/docs

## API接口

### 1. 任务处理接口

**端点**: `POST /api/task`

**请求格式**:
```json
{
    "tasks": [
        {
            "shelf_id": 125,
            "goal_id": 3
        }
    ],
    "max_steps": 1000
}
```

**参数说明**:
- `shelf_id`: 货架ID（正整数，根据环境地图而定）
- `goal_id`: 目标工作站ID（必须为1-3之间的整数，对应3个固定目标点）
  - `1`: 对应目标点 (7, 55)
  - `2`: 对应目标点 (13, 54)
  - `3`: 对应目标点 (16, 54)
- `max_steps`: 可选参数，最大执行步数限制

**重要提示**: 
- `goal_id` 必须为 **1、2 或 3**，超出此范围将返回400错误
- 如果传入 `null` 或不传 `goal_id`，系统将随机选择一个目标点

**响应格式**:
```json
{
    "status": "completed",
    "steps": 164,
    "task_shelf_id": 125,
    "assigned_agent_id": 2,
    "trajectory": [[3, 51], [4, 51], [5, 51], [8, 11]]
}
```

### 2. 健康检查

**端点**: `GET /api/health`

### 3. 模型信息

**端点**: `GET /api/model/info`

## 使用curl测试

```bash
# 健康检查
curl http://localhost:8001/api/health

# 模型信息
curl http://localhost:8001/api/model/info

# 任务处理
curl -X POST "http://localhost:8001/api/task" \
     -H "Content-Type: application/json" \
     -d '{
         "tasks": [
             {
                 "shelf_id": 125,
                 "goal_id": 3
             }
         ]
     }'
```

## 使用Swagger文档测试

1. 访问 http://localhost:8001/docs
2. 找到 `/api/task` 接口
3. 点击 "Try it out"
4. 修改请求参数:
```json
{
    "tasks": [
        {
            "shelf_id": 125,
            "goal_id": 3
        }
    ]
}
```
5. 点击 "Execute" 执行测试

## 故障排查

### 1. 模型文件不存在

**错误**: `FileNotFoundError: 模型路径不存在`

**解决方案**:
- 检查模型文件是否在正确位置
- 修改 `main_real.py` 中的 `checkpoint_path` 变量

### 2. 导入模块失败

**错误**: `ImportError: 导入原项目模块失败`

**解决方案**:
- 确保 `AGV-main/src` 目录存在
- 确保所有必要的Python文件都在
- 检查 `sys.path` 设置是否正确

### 3. CUDA内存不足

**错误**: `CUDA out of memory`

**解决方案**:
- 修改 `main_real.py`，设置 `config_dict["use_cuda"] = False`
- 使用CPU模式运行

### 4. 模型加载失败

**错误**: `模型权重加载失败`

**解决方案**:
- 检查模型文件是否完整
- 检查PyTorch版本是否匹配
- 查看完整的错误日志

## 性能优化

### 1. 模型预热

首次调用会比较慢，建议启动后先进行一次测试调用。

### 2. 批量处理

当前版本只支持单个任务处理。如需批量处理，可以:
- 多次调用API
- 修改代码支持批量任务

### 3. GPU加速

如果服务器有GPU:
- 确保CUDA和PyTorch GPU版本已安装
- 服务会自动使用GPU加速

## 模型信息

- **算法**: MAPPO (Multi-Agent PPO)
- **环境**: custom_env:r-bsd_hik-2agnormal-v2
- **智能体数量**: 2
- **动作空间**: 离散动作
- **观察空间**: 基于网格的局部观察

## 日志说明

服务会输出详细的日志信息，包括:
- 系统初始化过程
- 模型加载状态
- 任务执行详情
- 错误和警告信息

日志级别默认为INFO，可以在 `main_real.py` 中修改:
```python
self.logger.setLevel(logging.DEBUG)  # 更详细的日志
```

## 同时运行两个版本

可以同时运行模拟版本和真实模型版本:

```bash
# 终端1: 模拟版本（端口8000）
python run.py

# 终端2: 真实模型版本（端口8001）
python run_real.py
```

然后可以通过不同的端口访问不同的服务:
- 模拟版本: http://localhost:8000/docs
- 真实版本: http://localhost:8001/docs
