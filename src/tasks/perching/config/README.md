# 栖息任务配置

`src/assets/robots/brid/xmls/scene.xml` 是抓附场景的唯一来源，包含地面、树枝和唯一的
`perched` 关键帧。场景引用 `brid.xml` 中的机器人结构。MJLab 从场景 XML 读取树枝和
复位参考，再组装可批量复制的实体。

| 参数 | 维护位置 |
| --- | --- |
| 机器人结构、质量、惯量、关节、绳路及碰撞体 | `src/assets/robots/brid/xmls/brid.xml` |
| 树枝几何、接触参数及抓附初态 | `src/assets/robots/brid/xmls/scene.xml` |
| 执行器的增益、力和电压限幅、限速及响应 | `src/assets/robots/brid/brid_constants.py` |
| 步长、积分器和求解器 | `src/tasks/perching/config/sim_cfg.py` |
| 场景实体、动作范围、传感器和复位事件 | `src/tasks/perching/config/env_cfg.py` |

`perched` 复位时恢复双脚抱枝姿态、零速度以及执行器预紧。策略输出滑块和腿关节
的位置目标及脚趾绳长目标。零动作对应关键帧里的 `ctrl`，表现为固定的初始目标。
抓附的持续保持依赖策略反馈。

树枝外径 32 mm，硬芯直径 30 mm，1 mm 等效树皮通过接触 `margin` 建模。
接触距离 `dist` 衡量硬芯间隙，`max(0, margin - dist)` 衡量表层压缩。
`noslip` 保持为 0，与 MuJoCo-Warp 的支持范围一致。
