# 模型目录说明

## 解耦版本的模型管理

此目录用于存储解耦版本的模型文件。与原始版本不同，解耦版本不依赖AGV-main项目的模型结构。

## 文件结构

```
models/
├── README.md          # 说明文档
├── mappo_model/       # MAPPO模型目录
│   ├── agent.th       # 策略网络权重
│   └── meta.json      # 模型元数据
└── config/            # 配置备份
```

## 模型迁移

如果您想将原始AGV-main项目的模型迁移到解耦版本：

1. **复制模型文件**：
   ```bash
   # 从原始项目复制模型
   cp -r /root/AGV-main2617/AGV-main/results/models/mappo_seed991486068_custom_env:r-bsd_hik-2agnormal-v2_2025-12-09\ 22:16:59.099888/* ./mappo_model/
   ```

2. **重命名文件**：
   - 将模型文件重命名为 `agent.th`
   - 创建相应的元数据文件

## 模型格式

解耦版本使用简化的模型格式：

- `agent.th`：PyTorch模型权重文件
- `meta.json`：包含模型信息的JSON文件

```json
{
  "model_type": "mappo",
  "env_name": "custom_env:r-bsd_hik-2agnormal-v2",
  "n_agents": 2,
  "n_actions": 5,
  "created_at": "2025-12-09 22:16:59"
}
```

## 注意事项

1. **兼容性**：解耦版本可能与原始模型的权重不完全兼容
2. **性能**：如果使用随机初始化的权重，路径规划质量可能不如训练好的模型
3. **扩展性**：解耦版本更容易集成其他模型格式