#!/usr/bin/env python3
"""
AGV任务调度API启动脚本 - 解耦版本

完全独立于AGV-main/src项目，无需依赖原项目结构

使用方法:
1. 确保已安装必要的依赖
2. 运行此脚本启动服务

注意: 这是一个完全独立的版本，不依赖任何外部项目
"""

import os
import sys

# 检查当前目录
current_dir = os.path.dirname(os.path.abspath(__file__))
print("启动AGV任务调度API服务(解耦版本)...")
print("服务地址: http://localhost:8002")
print("API文档: http://localhost:8002/docs")
print("Redoc文档: http://localhost:8002/redoc")
print("=" * 60)
print("特性说明:")
print("✓ 完全独立，不依赖AGV-main/src项目")
print("✓ 内置环境模拟器")
print("✓ 独立的模型加载机制")
print("✓ 简化的配置管理")
print("=" * 60)
print("注意: 这是解耦版本，使用内置的模拟环境")
print("如需使用真实MAPPO模型，请使用main_real.py")
print("=" * 60)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "decoupled_main:app",
        host="0.0.0.0",
        port=8002,
        reload=False,
        log_level="info"
    )