# wingbox CUDA logview 可重定位运行包

本仓库对应 case **`fem_ENG_SCALE_C1_wingbox_1m_cuda_logview`**：

- 已编译 `bin/jlanczos_direct`
- PETSc / SLEPc / CUDA 用户态动态库（`runtime/lib`，约 1.25 GiB）
- 矩阵 `matrix/{K,C,M}` + `.info`
- `parameters.json`（四方法 shared-ST batch）

**目标机不必安装 PETSc / SLEPc。**

## 获取完整包（推荐）

GitHub 对单文件有 100MB 限制，因此 **大体积 `runtime/lib` 与矩阵二进制只放在 Release**，不进 git 历史。

```bash
git clone git@github.com:DBG2333/Jlanczos_test.git
cd Jlanczos_test
chmod +x fetch_release.sh run.sh
./fetch_release.sh          # 下载并解压 patch_all-full.tar.gz
./run.sh --preflight-only
./run.sh --smoke
```

也可手动从 [Releases](https://github.com/DBG2333/Jlanczos_test/releases) 下载 `patch_all-full.tar.gz`，在仓库根目录解压：

```bash
tar -xzf patch_all-full.tar.gz
```

## 目标机仍需

| 依赖 | 说明 |
|------|------|
| NVIDIA 驱动 | 需支持 CUDA 12 用户库（`nvidia-smi` 的 CUDA Version ≥ 12）；**不需要** nvcc 12 |
| OpenMPI 4.x | 提供 `mpiexec`（本包默认 `mpi_processes: 6`） |
| Python 3 | 仅运行启动器 |
| x86_64 Linux + 兼容 glibc | 与打包机同架构 |

## 用法

```bash
./run.sh --preflight-only     # 检查 OpenMPI / gfortran / 驱动 / ldd
./run.sh --smoke              # 真实加载矩阵后 early-stop
./run.sh --dry-run            # 只打印将执行的命令
./run.sh --method krylovschur # 建议先单方法验证
./run.sh                      # 四方法 shared-ST batch（显存紧张时可能 OOM）
```

输出：

- `output/shared_st_batch.log`（batch 模式）
- `output/<method>/eigs.csv`、`run.log`（拆分后）
- `output/smoke.log`（`--smoke`）

## 可重定位说明

- `bin/jlanczos_direct` 与 `runtime/lib/*.so` 的 RUNPATH 已设为 `$ORIGIN/...`，不依赖打包机绝对路径。
- OpenMPI（`mpiexec`、`libmpi.so.40`）与 `libgfortran.so.5` **未打包**，目标机需自备；启动时会做 preflight 检查。

## 目录结构

```text
parameters.json
run.sh
run_params.py
fetch_release.sh
matrix/                 # *.info 在 git；K/C/M 来自 Release
bin/jlanczos_direct
runtime/lib/            # 来自 Release（~1.25 GiB）
python/
output/
```

## 说明

- `LD_LIBRARY_PATH` 由 `run.sh` 指向 `runtime/lib`。
- 改 `nev`/`ncv`/`eps_types` 等：编辑 `parameters.json` 即可。
- 显存不足时可用 `./run.sh --method krylovschur` 或减小 `ncv`。
