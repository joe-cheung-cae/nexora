# 求解器主机端错误处理

WCSPH 和 Reference 的主机函数在返回 `Status` 或 `Result<T>` 的边界使用原生 `try`。紧随其后的 `NEXORA_SOLVER_CATCH` 保留求解器领域错误的状态，将 `std::bad_alloc` 转为 `resource_exhausted`，将其他标准异常转为 `execution_failure`。边界提供分配和执行失败消息。调用方需要保留异常原文时，执行失败消息传 `nullptr`。回调有专用错误约定时，直接使用对应的原生 `catch`。[架构概览](overview.md) · [生产实现](../../src/solver/SolverErrors.hpp)

候选值通过校验后才能写入已接受状态。已有操作返回的失败用 `solver::require` 传播，新发现的领域错误用 `solver::raise` 报告。步进边界可向宏传入 `solver::StepContext`，使 Debug 和 RelWithDebInfo 的标准错误包含调用位置、候选步号和步末物理时间。Release 返回相同的错误码和消息。[诊断配置](build-and-validation.md#host-solver-error-diagnostics)

## 运行示例

示例先发布密度 1050，再分别传入负密度和上游返回的字段不可写错误。每次失败都检查已接受的密度仍为 1050。从仓库根目录使用已供应的 Kokkos 5.2.2 Serial 及匹配的编译器运行。[示例源码](examples/host-errors/main.cpp) · [构建入口](examples/host-errors/CMakeLists.txt)

```sh
cmake -S docs/architecture/examples/host-errors -B build/host-errors-demo/debug -G Ninja \
  -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Debug
cmake --build build/host-errors-demo/debug --target nexora_host_errors_demo
./build/host-errors-demo/debug/nexora_host_errors_demo
```

自检通过时退出码为 0。Debug 和 RelWithDebInfo 各输出两条领域错误诊断，均带有 `step=2 time=0.5`。Release 运行时保持安静。
