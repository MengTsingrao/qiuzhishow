# 简单的Docker项目示例

这是一个使用Docker打包Python Flask应用的示例项目。

## 快速开始

### 1. 构建Docker镜像
```bash
docker build -t my-flask-app .

# 简单运行
docker run -d -p 5000:5000 --name flask-app my-flask-app

# 带环境变量运行
docker run -d -p 5000:5000 -e ENVIRONMENT=staging --name flask-app my-flask-app

# 映射本地目录（开发模式）
docker run -d -p 5000:5000 -v $(pwd):/app --name flask-app my-flask-app

# 检查健康状态
curl http://localhost:5000/health

# 访问主页
curl http://localhost:5000/

# 查看容器日志
docker logs flask-app

# 进入容器
docker exec -it flask-app /bin/bash

# 停止容器
docker stop flask-app

# 删除容器
docker rm flask-app

# 删除镜像
docker rmi my-flask-app