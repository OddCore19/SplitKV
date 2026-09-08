"""SplitKV 配置包：把 YAML（集群描述 + 设备预设）合并成 Environment。

设计分层：

- ``presets/devices/``：设备目录，每张卡一个预设文件，随仓库分发（开箱即用）；
- 集群描述 YAML：用户自己写，引用设备预设，描述 worker 组成 + 拓扑 + 缓存；
- ``loader.py``：合并两者，产出不可变的 :class:`Environment`。
"""

from .loader import load_environment

__all__ = ["load_environment"]
