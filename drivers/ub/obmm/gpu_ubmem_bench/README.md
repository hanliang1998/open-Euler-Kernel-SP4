# GPU 访问 cacheable 远端 DRAM

这个目录按 ublmbench 的测试项，测量 **node2 上的 GPU** 访问 **node1 借来的主机内存**。映射必须是 cacheable 的 NUMA 借用。非 cacheable 的 share 映射不在这套测试里。

ublmbench 的计时访问由 CPU 发出。这里每一次计时访问都由 GPU 的 `ld.global` / `st.global` 发出。

## 和 ublmbench 的对应关系

| 本目录 | ublmbench | 测什么 |
|--------|-----------|--------|
| `check` | 数据校验 | GPU 读 CPU 写入的数据，GPU 写完后 CPU 再核对 |
| `lat_rd` | `lat_mem_rd_ub` | 指针追逐读时延。默认随机顺序，也可 `seq` |
| `lat_wr` | `lat_mem_wr_ub` | `(追逐 + 写 + membar.sys) - 同粒度的读时延`。默认随机顺序，也可 `seq` |
| `traverse` | `traverse_lat_rd_ub_64B` | 按粒度顺序读完整块 64MB |
| `bw` | `bw_mem_ub` | 带宽上限：`rd` 读、`wr` 写、`rdwr` 读后写，各输出一行 |

时延和遍历的粒度：`4 8 16 32 64 128 256 512 1024 264 656`。带宽不分粒度。

A100 一个线程一次最多访问 16B。16B 以内由一个线程完成；更大的粒度由一组（最多 32 个）线程共同完成，每个线程负责其中连续的 16B：

| 粒度 | 线程数 `threads` | 指令数 `gpu_ops` |
|---|---|---|
| 4B / 8B / 16B | 1 | 1 |
| 32B / 64B / 128B / 256B / 512B | 2 / 4 / 8 / 16 / 32 | 1 |
| 1024B | 32 | 2 |
| 264B | 17 | 2（16 个线程各 16B，再加 1 个线程 8B） |
| 656B | 32 | 2（32 个线程各 16B，再加 9 个线程各 16B） |

同一条指令里相邻的访问会合并成缓存行请求，这是 GPU 正常的访问方式。`threads` 和 `gpu_ops` 都会输出在结果里。大于 64B 的粒度，时延测试的每个位置都从 128B 边界开始。

带宽测的是 GPU `ld` / `st` 能达到的上限。相邻线程访问相邻的 16B，GPU 可以把它们合并成完整的 128B 缓存行请求。每次计时连续启动 16 遍 kernel，每遍访问整块 64MB。程序依次用 4096 到 131072 个线程各测一组，每组先预热，再取 3 次的中位数，最后输出最高的一组：

```text
bw op=rd max_MBps=<带宽> threads=<达到最高带宽时的线程数>
```

`rdwr` 的每个线程先读 16B，加 1 后写回原地址，带宽把读和写的字节都算进去，单方向是它的一半。

写时延每一步先读下一个下标，再写同一个位置，最后用 `membar.sys` 等待写入在系统范围内完成。输出三个时间：

```text
raw_ns   读 + 写 + membar.sys 的总时间
rd_ns    同粒度、同顺序、同步数的读时延，每次测之前同样重写指针链并清 CPU 缓存
ns       raw_ns - rd_ns，即写入并确认完成的时间
```

写入的值由读到的数据算出，所以读全部回来之后才会开始写，两段时间不重叠。`ns` 包含 `membar.sys` 自身的等待，不是写入单独的耗时。

4B 写时延的指针追逐仍用 8B 读取下一个下标，`rd_ns` 也按 8B 测。

一组线程的数据全部到齐后，才把下一个下标广播给所有线程，所以时延是整个粒度读完的时间。需要两条指令的粒度，两条会连续发出，再一起等待。为了保持这个顺序，时延和遍历的 PTX 用 `-O1` 编译。读不用 `volatile`，因为它会让 A100 每次只完成一个 32B。

没有 `threads=` 字段的旧日志，大粒度是由一个线程分多次访问的，32B 及以上的读写时延不能和新结果比较。4B 到 16B 的读时延可以比较。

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
./gpu_ubmem_bench lat_wr <numa-id> 64 seq
./gpu_ubmem_bench traverse <numa-id> 64
./gpu_ubmem_bench bw <numa-id>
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
runtest/bw/001.log
```

按类型查找时，直接打开对应文件夹。例如第二次测试的带宽在 `runtest/bw/002.log`。

画图前需要 matplotlib：

```shell
python3 -m pip install matplotlib
python3 plot_result.py 001
```

图和数据分开存放，编号 `001` 的图是：

```text
runplot/latency/001.png     读时延和写时延，画在同一张图
runplot/traverse/001.png    遍历
runplot/bw/001.png          带宽上限，三根柱子
```

曲线的每个点都标出数值。时延图的读和写默认都画随机访问（`random`），加 `--order seq` 画顺序访问。`lat_rd` 里删掉的行会从 `runtest/raw/` 里找回。旧日志的写时延只有 `raw_ns` 和 `base_ns`，画图时会改用 `raw_ns` 减去同一次测试里同粒度、同顺序的读时延。旧日志的写时延只测了随机顺序，选 `seq` 时写仍画随机，图例会标明。

`check` 只有核对结果，不画图。旧版按粒度测带宽的日志仍可拆分和画图，结果在 `bw_rd`、`bw_frd` 等目录。

## 用 nvbandwidth 交叉验证

`build_nvbandwidth.sh` 编译 NVIDIA 的 nvbandwidth，并打上 `nvbandwidth_host_numa.patch`。环境变量 `NVBW_HOST_NUMA` 指定主机测试缓冲区所在的 NUMA 节点，不设置时和原版一样测本地内存。

```shell
./build_nvbandwidth.sh
cd /home/netlab/nvbandwidth
./nvbandwidth -t host_device_latency_sm                     # 本地
NVBW_HOST_NUMA=<numa-id> ./nvbandwidth -t host_device_latency_sm   # 远端
NVBW_HOST_NUMA=<numa-id> ./nvbandwidth -b 64 -t host_to_device_memcpy_sm device_to_host_memcpy_sm
```

远端测试会打印 `host buffer: 2 MiB on NUMA node <numa-id>`，表示每一页都已确认在该节点上。带宽默认用 512MB 缓冲区，超过默认借用的 128MB，所以要加 `-b 64`。节点空闲内存不够时，程序会报错，不会改用本地内存。

时延测试默认在 CPU 写完指针链后不清缓存，GPU 读到的数据可能来自 node2 的 CPU 缓存。`nvbandwidth_flush_cache.patch` 增加环境变量 `NVBW_FLUSH_CACHE` 来排除这个影响，只对 `host_device_latency_sm` 生效：

| 取值 | 行为 |
|---|---|
| 不设置 | 不清缓存，和原版一样 |
| `once` | 写完指针链后清一次 |
| `each` | 写完后清一次，并且每次启动 GPU 计时前再清一次 |

```shell
NVBW_FLUSH_CACHE=once NVBW_HOST_NUMA=<numa-id> ./nvbandwidth -t host_device_latency_sm
NVBW_FLUSH_CACHE=each NVBW_HOST_NUMA=<numa-id> ./nvbandwidth -t host_device_latency_sm
```

需要 `each` 是因为一次采样会在每个 SM 上各启动一次 GPU，每次都从链头读同一段数据。如果前一次读取把数据带回了 CPU 缓存，只清一次就只对第一次有效。清缓存的时间不计入时延。
