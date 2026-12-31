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
| `scatter` | ascend-copy-bench 的离散拷贝 | 随机 656B 记录在远端内存和 GPU 显存之间拷贝，`h2d` / `d2h` 两个方向 |
| `page` | 每 4K 页只读前 656B | 两种方法：`w1` 一个 warp 发两条读，`w2` 两个 warp 各发一条读 |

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

## 离散拷贝 scatter

参照 ascend-copy-bench 的离散用例，模拟 KV cache 放在远端内存、按条取回 GPU 的访问方式：

- 远端 64MB 分成 768B 的槽，每个槽从 128B 边界开始，存一条 656B 记录。GPU 显存里有同样的一块。
- 用固定种子随机选 16384 条记录（与参考仓库的 64 × 256 条相同），组成 `(源偏移, 目标偏移)` 地址表，放在 GPU 显存里。源和目标都不重复，顺序随机。
- `h2d` 从远端拷到 GPU 显存，`d2h` 反过来。
- **一个 warp 负责一条记录**：656B = 41 × 16B，第一条指令 32 个线程各 16B，共 512B；第二条指令 9 个线程各 16B。两条读连续发出，数据回来后再写。
- 同时拷贝的 warp 数依次取 1、4、16、64、256、1024、2048、4096，每档各输出一行，最后输出带宽最高的一档。

计时用 CUDA event，每一遍拷完全部 16384 条，每次测 16 遍，取 3 次的中位数。每一遍之前先写 128MB 显存，把 A100 的 40MB L2 清掉，这段时间不计入，所以记录不会从上一遍留下的 L2 里读到。

预热之后把目标区填成 `0x41`，计时结束后逐字节核对两侧的整块 64MB：目标里每条记录都要正确，其余字节必须仍是 `0x41`，源数据不能变。有错误时程序打印错误字节数并退出。

```text
scatter op=h2d record=656 slot=768 records=16384 warps=<warp 数> MBps=<带宽> ns_per_record=<每条耗时> bad_bytes=0
scatter op=h2d max_MBps=<最高带宽> warps=<对应的 warp 数>
```

- `MBps` 只算一次 656B 的有效数据，不把读和写加在一起，和参考仓库一致。
- `ns_per_record` 是总时间除以记录数。`warps=1` 时一条拷完才开始下一条，接近单条记录的耗时（读回来再写出）；warp 多时它是吞吐的倒数。
- 每一遍都要启动一次 kernel，启动开销约几微秒，相对一遍的时间很小。

和 `bw` 的区别：`bw` 是整块连续读写；scatter 每条只有 656B，地址随机，每条会碰到 6 个 128B 缓存行，更接近真实业务。

## 4K 页跨步 page

每个 4K 页只访问开头的一段，页与页之间的其余字节不访问。带宽分别测读和写，时延只测读。粒度是 `16 64 128 256 264 512 656 1024 2048 4096`。借用 4GiB，测试默认映射其中 3072MiB。`GPU_UBMEM_PAGE_MB` 可以改大小，但不能少于 6912 页，也不能超过节点上的空闲内存。原来的时延、遍历、带宽和 scatter 仍只用 64MB。

一个 warp 一条指令最多读 512B。粒度不超过 512B 时只用 1 个 warp。更大的粒度按每 512B 增加 warp：

| 粒度 | `w1` 一个 warp | `w2` 每 512B 一个 warp |
|---|---|---|
| 16B 到 512B，含 264B | 1 个 warp | 与 `w1` 相同，只测 `w1` |
| 656B | 1 个 warp，2 条指令 | 2 个 warp |
| 1024B | 1 个 warp，2 条指令 | 2 个 warp |
| 2048B | 1 个 warp，4 条指令 | 4 个 warp |
| 4096B | 1 个 warp，8 条指令 | 8 个 warp |

1024B 是 2 个 warp，不是 3 个。3 个 warp 一次能覆盖 1536B，对不上 2 的幂次粒度。

带宽每次都让 6912 个 warp 同时访问。粒度大于 512B 时，一页由多个 warp 合在一起访问，每个 warp 最多访问 512B。每个粒度都把映射的 3GB 空间走完一遍，走到最后一页就停止。粒度不同时，一轮覆盖的页数不同，所以轮数也不相同。计时用 CUDA event，先预热，再取 3 次中位数。

```text
page_bw grain=<粒度> op=rd method=wave warps=6912 page_warps=<每页 warp 数> rounds=<本粒度轮数> pages=<页数> MBps=<有效数据> line_MBps=<按缓存行>
page_bw grain=<粒度> op=wr method=wave warps=6912 page_warps=<每页 warp 数> rounds=<本粒度轮数> pages=<页数> MBps=<有效数据> line_MBps=<按缓存行>
```

写带宽的地址和粒度与读相同，只是把读换成写。写 kernel 结束前执行 `membar.sys`，所以写带宽包含等待写入在系统范围内完成的时间。写完后程序抽查几页，确认数据已经落到主机内存，并且没有写到这一段之外。没有写时延测试。

全部粒度跑完后，再测两组 1024B 写带宽，用来比较同一页内地址是否连续。两组都是每页 2 个 warp、每个 warp 写 512B，总 warp 数仍是 6912：

- `contig`：两个 warp 分别写同一页的 0–511B 和 512–1023B。
- `gap`：两个 warp 分别写同一页的 0–511B 和 2048–2559B，中间空 1024B。

```text
page_merge layout=contig grain=1024 warps=6912 page_warps=2 rounds=<轮数> pages=<页数> MBps=<有效数据>
page_merge layout=gap grain=1024 warps=6912 page_warps=2 rounds=<轮数> pages=<页数> MBps=<有效数据>
```

时延是指针追逐。这一页要读的字节全部回来之后，才读取下一页。`ns` 是总时间除以页数。

```text
page_lat grain=<粒度> method=w1 order=random ns=<每页时延> steps=<页数> warps=<每页 warp 数>
```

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
SIZE=4G ./run.sh setup
```

借用 4GiB。`page` 默认只映射 3072MiB，不要把整个节点映射满。原来的 128MB 借用不够跑 `page`。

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
./gpu_ubmem_bench scatter <numa-id>
./gpu_ubmem_bench scatter <numa-id> h2d
./gpu_ubmem_bench page <numa-id>
./gpu_ubmem_bench all <numa-id>
```

`local` 表示访问 node2 自己的主机内存，用来对照：

```shell
./run.sh local
```

时延、遍历、带宽和 scatter 把 64MB 绑到指定 NUMA 节点，`page` 默认绑 3072MiB。程序确认第一页落在该节点，再用 `cuMemHostRegister` 交给 GPU。若 `cuMemHostRegister` 失败，先确认用的是 NUMA 借用，而不是地址落在 GPU DMA 范围之外的 share 映射。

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
runtest/scatter/001.log
runtest/page_lat/001.log
runtest/page_bw/001.log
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
runplot/scatter/001.png     离散拷贝：左边带宽，右边每条耗时，横轴是 warp 数
runplot/page_lat/001.png    4K 页追逐时延，两种方法
runplot/page_bw/001.png     4K 页带宽，两种方法
```

曲线的每个点都标出数值。时延图的读和写默认都画随机访问（`random`），加 `--order seq` 画顺序访问。`lat_rd` 里删掉的行会从 `runtest/raw/` 里找回。旧日志的写时延只有 `raw_ns` 和 `base_ns`，画图时会改用 `raw_ns` 减去同一次测试里同粒度、同顺序的读时延。旧日志的写时延只测了随机顺序，选 `seq` 时写仍画随机，图例会标明。

`check` 只有核对结果，不画图。旧版按粒度测带宽的日志仍可拆分和画图，结果在 `bw_rd`、`bw_frd` 等目录。

`page` 的结果也可以单独拆成三个目录，都在 `runtest/` 下：

```shell
python3 split_page.py gpu_remote_test37
python3 plot_page.py 001
```

```text
runtest/single warp muilte instraction/001.log    w1 时延
runtest/muilte warp single instraction/001.log    w2 时延
runtest/read write bandwidth/001.log              读带宽和写带宽
```

`plot_page.py` 画出三张折线图，每个点标出数值。时延从 ns 换成 us，带宽从 MB/s 换成 GB/s。图在 `runplot/` 下对应的三个目录里。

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
