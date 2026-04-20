# 场景物品自动摆放说明

这个目录里的核心能力是：

输入一份任务 JSON：
- 背景模型
- 一组待摆放物体
- 风格标签

输出一份可直接给前端使用的摆放结果 JSON：
- `position`
- `rotation`
- `scale`
- `move_range_cm`


## 1. 后端应该调用哪个函数

后端直接调用：

```python
from placement_planner import generate_scene_layout
```

函数签名：

```python
generate_scene_layout(
    api_key: str,
    input_payload: dict,
    model: str = "doubao-1-5-pro-32k-250115",
    endpoint: str = "https://ark.cn-beijing.volces.com/api/v3/chat/completions",
    timeout_seconds: int = 45,
    verbose: bool = True,
) -> dict
```

推荐后端调用方式：

```python
from placement_planner import generate_scene_layout


def run_layout(task_json: dict, volc_api_key: str | None) -> dict:
    result = generate_scene_layout(
        api_key=volc_api_key or "",
        input_payload=task_json,
        verbose=False,
    )
    return result
```

说明：
- `api_key=""`：不走 AI 规划，只走默认规划 + 规则求解
- `api_key` 非空：先走 AI 布局规划，再走规则求解
- `verbose=False`：推荐后端服务里关闭日志


## 2. 当前推荐的后端接入方式

### 推荐方式

后端收到请求后：

1. 准备任务 JSON
2. 调 `generate_scene_layout(...)`
3. 把函数返回值直接返回给前端

也就是说：

- 后端不需要自己计算坐标
- 后端不需要自己做碰撞处理
- 后端不需要自己调 AI 生成最终坐标

后端只负责：
- 收输入
- 调主函数
- 返回结果


## 3. 输入 JSON 格式

当前函数接收的 `input_payload` 结构如下：

```json
{
  "task_id": "task_001",
  "style_tags": ["minimal", "clean"],
  "budget_tier": "medium",
  "background_model_url": "/absolute/path/to/desk.glb",
  "models": [
    {
      "object_id": "obj_001",
      "label": "laptop",
      "model_url": "/absolute/path/to/laptop.glb"
    },
    {
      "object_id": "obj_002",
      "label": "monitor",
      "model_url": "/absolute/path/to/monitor.glb"
    }
  ]
}
```

### 字段说明

- `task_id`: 任务 id
- `style_tags`: 风格标签数组
- `budget_tier`: 预算等级，当前主要保留，未深度使用
- `background_model_url`: 背景模型路径
- `models`: 要摆放的物体列表

每个物体包含：
- `object_id`: 唯一 id
- `label`: 物体语义标签，例如 `laptop`、`monitor`、`keyboard`、`book`
- `model_url`: 模型路径


## 4. 输出 JSON 格式

函数返回值结构如下：

```json
{
  "task_id": "task_001",
  "background_url": "/absolute/path/to/desk.glb",
  "placements": [
    {
      "object_id": "obj_001",
      "model_url": "/absolute/path/to/laptop.glb",
      "position": [-22.564, 48.0, 7.795],
      "rotation": [160.018, 0.023, -179.937],
      "scale": 0.284,
      "move_range_cm": {
        "x_min": -29.01,
        "x_max": -11.597,
        "y_min": 48.0,
        "y_max": 50.0
      }
    }
  ]
}
```

### 字段说明

- `position`: `[x, y, z]`，单位 cm
- `rotation`: `[x, y, z]`，单位 degree
- `scale`: 缩放比例
- `move_range_cm`: 当前版本保留 `x/y` 范围

注意：
- 当前桌面碰撞主要是在 `x/z` 平面里做的
- 但输出结构为了兼容原始约定，目前仍然保留 `move_range_cm.x/y`
- 如果后端和前端后续要严格支持拖拽约束，建议后续扩展为 `x/z` 范围


## 5. 当前算法结构

当前已经改成“两阶段”结构：

### 第一阶段：AI 布局规划

AI 不直接输出最终坐标。

AI 负责输出一个中间规划结果 `layout_plan`，决定：
- 每个物体在哪个区域
- 面向哪一侧
- 和哪些物体靠近
- 和哪些物体避让
- 哪些物体优先级更高

内部规划结构大致如下：

```json
{
  "scene_intent": {
    "layout_style": "minimal_clean",
    "density": "airy",
    "focus_region": "back_center"
  },
  "object_plan": [
    {
      "object_id": "obj_001",
      "region": "front_left",
      "anchor": "desk_surface",
      "facing": "user",
      "near": [],
      "avoid": ["obj_003"],
      "priority": 2
    }
  ]
}
```

### 第二阶段：规则求解

规则层根据：
- 背景桌面 bbox
- 物体 bbox
- 物体稳定放置姿态
- AI 规划结果 `layout_plan`

求解出最终：
- `position`
- `rotation`
- `scale`

并做：
- 台面贴合
- 区域映射
- 碰撞消解
- 边界裁剪


## 6. AI 输入的内容是什么

传给 AI 的不是最终坐标，而是规划上下文：

1. 原始任务 JSON
2. 风格参数 `style_profile`
3. 几何信息 `geometry_meta`
4. 默认布局规划 `default_layout_plan`

AI 输出的是：
- `layout_plan`

而不是最终 `placements`


## 7. 不传 API Key 会怎么样

如果：

```python
api_key = ""
```

则函数会：

1. 跳过 AI 布局规划
2. 使用默认 `layout_plan`
3. 仍然继续做规则求解

所以即使不联网，也能完整跑通一套：

默认规划 -> 几何求解 -> 碰撞处理 -> 输出最终 JSON


## 8. 模型路径要求

当前版本**最稳定的方式**是传本地绝对路径。

例如：

```json
"background_model_url": "/Users/xxx/project/input_model/desk.glb"
```

```json
"model_url": "/Users/xxx/project/input_model/laptop.glb"
```

原因：
- 当前几何解析和稳定姿态求解都依赖本地可访问 GLB
- 如果传的是线上 URL，当前代码不会自动下载到本地再解析

### 如果后端接的是线上 URL

建议后端先做一层：

1. 下载 GLB 到本地临时目录
2. 把临时文件绝对路径传给 `generate_scene_layout`


## 9. 依赖说明

### 核心依赖

主算法建议安装：

```bash
python3 -m pip install trimesh scipy
```

### 可视化测试依赖

如果需要运行本地查看器：

```bash
python3 -m pip install 'pyglet<2'
```


## 10. 本地测试方式

### 方式一：只看 JSON 输出

```bash
/usr/local/bin/python3 /Users/jan/Desktop/model_placement/test_placement_planner.py
```

说明：
- 使用 `test_placement_planner.py` 里写死的测试输入
- 直接打印结果 JSON

### 方式二：读取 JSON 文件并导出预览场景

```bash
/usr/local/bin/python3 /Users/jan/Desktop/model_placement/test_json_viewer.py --no-show
```

说明：
- 读取 `demo_task.json`
- 调主函数
- 输出 `demo_output.json`
- 导出 `demo_preview_scene.glb`

### 方式三：尝试打开查看器

```bash
/usr/local/bin/python3 /Users/jan/Desktop/model_placement/test_json_viewer.py
```

说明：
- 如果当前环境支持 GUI，会尝试打开查看器
- 如果环境不支持 GUI，会自动退化成导出 `demo_preview_scene.glb`


## 11. 后端接入时最重要的注意事项

### 1. 后端实际只调一个函数

就是：

```python
generate_scene_layout(...)
```

### 2. 优先传本地绝对路径

不要直接把线上 URL 原样塞给核心函数做几何求解。

### 3. 服务环境建议关闭 verbose

```python
verbose=False
```

### 4. 当前输出是最终摆放结果

后端不需要再自己重新算坐标。

### 5. AI 只是规划层，不是最终坐标层

这点是当前版本最重要的设计原则。


## 12. 当前已知限制

### 1. `move_range_cm` 仍是旧格式

当前结构保留了 `x/y`，但桌面求解实际主要发生在 `x/z` 平面。

### 2. 线上 URL 不会自动下载

如果模型不在本地，后端需要先做下载。

### 3. 某些资产本身建模姿态如果很奇怪

即使做了稳定姿态求解，仍然可能需要单模型 override。


## 13. 建议后端封装一个服务函数

建议后端对外暴露的服务层不要直接把算法细节露出去，而是包一层：

```python
from placement_planner import generate_scene_layout


def layout_service(task_payload: dict, api_key: str | None = None) -> dict:
    return generate_scene_layout(
        api_key=api_key or "",
        input_payload=task_payload,
        verbose=False,
    )
```

这样后面内部算法更新时，后端接口可以保持稳定。
