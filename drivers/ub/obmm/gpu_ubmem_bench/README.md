# GPU 访问 cacheable 远端 DRAM

这个目录按 ublmbench 的测试项，测量 **node2 上的 GPU** 访问 **node1 借来的主机内存**。映射必须是 cacheable 的 NUMA 借用。非 cacheable 的 share 映射不在这套测试里。

ublmbench 的计时访问由 CPU 发出。这里每一次计时访问都由 GPU 的 `ld.global` / `st.global` 发出。

## 和 ublmbench 的对应关系

| 本目录 | ublmbench | 测什么 |
|--------|-----------|--------|
| `check` | 数据校验 | GPU 读 CPU 写入的数据，GPU 写完后 CPU 再核对 |
| `lat_rd` | `lat_mem_rd_ub` | 指针追逐读时延。默认随机顺序，也可 `seq` |
| `lat_wr` | `lat_mem_wr_ub` | `(追逐 + 写 + membar.sys) - (追逐 + membar.sys)` |
| `traverse` | `traverse_lat_rd_ub_64B` | 按粒度顺序读完整块 64MB |
| `bw` | `bw_mem_ub` / `bw_mem_ub_64B` | `rd wr rdwr frd fwr frdwr` |

粒度：`4 8 16 32 64 128 256 512 1024 264 656`。

A100 一条访存指令最多 16B。大于 16B 的粒度会拆成多条 16B 访问，余数再补 8B 或 4B。输出里的 `gpu_ops` 是这一粒度实际发出的指令条数。例如 64B 是 4 条 16B，264B 是 16 条 16B 加 1 条 8B。

稀疏带宽 `rd` / `wr` / `rdwr` 的步长是粒度的 4 倍，和 ublmbench 一样。满带宽 `frd` / `fwr` / `frdwr` 按粒度连续访问。步长会向上对齐到该粒度所用指令的对齐要求，所以 264B 和 656B 的满带宽步长分别是 272B 和 656B。

带宽按 GPU 实际发出的读写字节计算，`rdwr` 和 `frdwr` 把读和写都算进去。ublmbench 的带宽数字按整块缓冲区大小计算，稀疏访问时两边的数字不能直接对比。4B 写时延的指针追逐仍用 8B 读取下一个下标。时延测试使用 `volatile` 读写，避免编译器删掉 4B、8B 基准轮里的追逐读。写时延在每一步用 `membar.sys` 等待这次访问在系统范围内完成。

读时延使用 64MB 工作集，大于 A100 的 L2，随机追逐基本落在远端 DRAM。时延和遍历用 GPU `clock64` 计时，带宽用 CUDA event 计时。每项先预热，再取 3 次的中位数。

## 编译

在 node2 上：

```shell
cd drivers/ub/obmm/gpu_ubmem_bench
make
```

只需要 `gcc` 和 NVIDIA 驱动里的 `libcuda.so.1`。PTX 在运行时由驱动加载，不要求 `nvcc` 或 `ptxas` 在 PATH 里。

## 运行

node1 保持内存借出。在 node2 上先建立 cacheable NUMA 借用：

```shell
./run.sh setup
```

记下打印的 numa-id，然后：

```shell
./run.sh measure <numa-id>
```

也可以单独跑一项：

```shell
./gpu_ubmem_bench check <numa-id>
./gpu_ubmem_bench lat_rd <numa-id> 64 random
./gpu_ubmem_bench lat_rd <numa-id> 64 seq
./gpu_ubmem_bench lat_wr <numa-id> 64
./gpu_ubmem_bench traverse <numa-id> 64
./gpu_ubmem_bench bw <numa-id> frd 64
./gpu_ubmem_bench all <numa-id>
```

`local` 表示访问 node2 自己的主机内存，用来对照：

```shell
./run.sh local
```

程序会把 64MB 绑到指定 NUMA 节点，确认第一页落在该节点，再用 `cuMemHostRegister` 交给 GPU。若 `cuMemHostRegister` 失败，先确认用的是 NUMA 借用，而不是地址落在 GPU DMA 范围之外的 share 映射。

`mlock` 失败时程序会继续跑，但建议把 memlock 限制放开，避免测试过程中页被换出。

如果驱动拒绝加载内核，可以先导出 PTX：

```shell
./gpu_ubmem_bench dump 64
```

## 整理结果和画图

先把一次完整输出存成日志，再拆分。同一次拆分里，每种类型都使用同一个编号。下一次再拆，编号加一。

```shell
./run.sh measure <numa-id> | tee remote.log
python3 split_result.py remote.log
```

拆分结果在 `runtest/`：

```text
runtest/raw/001.log
runtest/lat_rd/001.log
runtest/lat_wr/001.log
runtest/traverse/001.log
runtest/bw_frd/001.log
```

按类型查找时，直接打开对应文件夹。例如第二次测试的连续读带宽在 `runtest/bw_frd/002.log`。

画图前需要 matplotlib：

```shell
python3 -m pip install matplotlib
python3 plot_result.py 001
```

图和数据分开存放。编号 `001` 的图在 `runplot/<类型>/001.png`，例如 `runplot/lat_rd/001.png`。`check` 只有核对结果，不画曲线。
