# 05. Linux 静/动态库部署与 C ABI 边界

核心目标：掌握 Linux 静态库与动态库的链接、符号可见性及部署排错方法，理解芯片 Runtime SDK 对外暴露稳定 C ABI 的工程规范。

---

## 1. Linux 编译链接与 `.a` / `.so` 部署排错

```mermaid
flowchart LR
    SRC["源码 (.cpp)"] -- "编译" --> OBJ["目标文件 (.o)"]
    OBJ -- "ar 归档" --> A["静态库 (.a)\n链接期合入可执行文件\n部署无外部依赖，体积较大"]
    OBJ -- "ld -shared" --> SO["动态库 (.so)\n运行期由动态链接器 ld.so 加载\n便于升级，但需严格管理 ABI 与路径"]
```

### Linux 部署常见问题与诊断命令

| 常见故障 | 诊断命令 | 典型根因与处理方式 |
|---|---|---|
| 找不到共享库（`cannot open shared object file`） | `ldd ./hrl_cli` | 缺少运行期搜索路径，应配置 `RPATH`（`-Wl,-rpath,$ORIGIN`）或 `LD_LIBRARY_PATH` |
| 链接期未定义符号（`undefined reference`） | `nm -D -C libhrl.so \| grep Gemm` | 静态库链接顺序错误、遗漏依赖库，或 `extern "C"` 声明不一致导致符号修饰名不匹配 |
| 跨环境报 `GLIBC_2.xx not found` | `readelf -d` / `strings lib.so \| grep GLIBC_` | 构建环境 glibc 版本高于目标部署环境，应在目标基线容器/工具链内构建发布包 |
| 多依赖库间发生同名符号覆盖 | `nm -D` + `-fvisibility=hidden` | 默认隐藏库内私有符号，仅对公共 API 显式标注导出属性 |

---

## 2. 芯片 Runtime SDK 的 C ABI 边界规范

主流异构计算运行时（如 `libcudart.so`、`libascendcl.so`、ONNX Runtime C API）普遍采用“**内部现代 C++ 实现、对外暴露纯 C 接口**”的分层设计：

```mermaid
flowchart LR
    subgraph Bad["直接跨 .so 暴露 C++ 类与 STL（存在 ABI 兼容风险）"]
        B1["调用方（GCC 11 / 不同 STL 配置）"] -- "Name Mangling 差异\nSTL 布局不一致\n异常跨库传播崩溃" --> B2["SDK 动态库（GCC 14）"]
    end
    subgraph Good["标准工程方案：内部 C++20 + 边界纯 C ABI"]
        G1["C++ / Python ctypes / Rust / Go"] -- "extern C + 不透明句柄 hrl_device_t*\n+ 整型错误码 hrl_status_t" --> G2["libhrl_runtime.so\n（内部自由使用 C++20）"]
    end
```

**边界设计三条基本原则**：
1. **不透明句柄（Opaque Handle）**：对外仅暴露前向声明指针（如 `typedef struct hrl_device* hrl_device_t;`），隐藏内部结构体布局以维持二进制兼容性。
2. **错误码替代跨边界异常**：C++ 异常禁止跨越 `extern "C"` 动态库边界，统一以状态码返回错误信息。
3. **对称资源管理**：由 SDK 分配的资源必须通过 SDK 提供的销毁函数释放，避免跨动态库堆管理器不匹配。

---

## 3. 仓库构建与验证入口

- CMake 顶层构建与预设：[CMakeLists.txt](../../CMakeLists.txt)、[CMakePresets.json](../../CMakePresets.json)
- 基础微基准与检错入口：`make foundations`、`make asan`
