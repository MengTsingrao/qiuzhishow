#!/usr/bin/env python3
"""
AGV任务调度API启动脚本 - 真实模型版本

使用方法:
1. 确保原项目AGV-main的依赖已安装
2. 确保模型文件存在于指定路径
3. 运行此脚本启动服务

注意: 首次启动时会加载模型，可能需要一些时间
"""

import os
import sys

# 检查是否在正确的目录
if not os.path.exists("/root/AGV-main2617/AGV-main/src"):
    print("错误: 未找到原项目AGV-main/src目录")
    print("请确保项目结构正确:")
    print("  AGV-main2617/")
    print("    ├── AGV-main/src/")
    print("    └── fastapi_test/")
    sys.exit(1)

# 检查模型文件是否存在
model_path = "/root/AGV-main2617/AGV-main/results/models/mappo_seed991486068_custom_env:r-bsd_hik-2agnormal-v2_2025-12-09 22:16:59.099888"
if not os.path.exists(model_path):
    print(f"警告: 模型路径不存在: {model_path}")
    print("请确认模型文件位置，或修改main_real.py中的checkpoint_path")
    print("服务将尝试启动，但可能无法加载模型权重")

print("启动AGV任务调度API服务(真实模型版本)...")
print("服务地址: http://localhost:8001")
print("API文档: http://localhost:8001/docs")
print("Redoc文档: http://localhost:8001/redoc")
print("=" * 60)
print("注意: 首次启动将加载MAPPO模型，可能需要几十秒时间")
print("请耐心等待模型加载完成...")
print("=" * 60)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main_real:app",
        host="0.0.0.0",
        port=8001,
        reload=False,  # 真实模型不支持热重载
        log_level="info"
    )
