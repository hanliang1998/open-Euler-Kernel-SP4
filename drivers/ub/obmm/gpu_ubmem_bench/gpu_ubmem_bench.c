/*
 * GPU benchmarks for cacheable remote host DRAM.
 *
 * The cases follow ublmbench, but every timed access is a GPU ld/st on the
 * importer, against memory borrowed as a cacheable NUMA node:
 *   check     GPU read and GPU write correctness
 *   lat_rd    pointer-chase read latency, random and sequential
 *   lat_wr    write latency = (chase + store + membar) - chase
 *   traverse  sequential read of the whole region
 *   bw        peak read, write and read-then-write bandwidth
 *   scatter   copy of random 656B records, remote <-> GPU memory, one warp
 *             per record, at several numbers of warps
 *   page      first 656B of every 4K page: bandwidth with 64*108 warps, and
 *             pointer-chase latency. w1 is one warp and two loads, w2 is two
 *             warps and one load each
 *
 * An A100 thread moves at most 16 bytes per ld/st. Up to 16B, one thread makes
 * the access. A larger grain is shared by the threads of one warp, 16B each, so
 * one instruction covers up to 512B and the GPU merges it into full lines.
 *
 * Build:
 *   make
 * Run on node2 after the cacheable NUMA borrow exists:
 *   ./gpu_ubmem_bench all <numa-id>
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/syscall.h>

#define MPOL_BIND 2
#define MPOL_MF_MOVE 2
#define MPOL_MF_STRICT 1
#define CU_MEMHOSTREGISTER_PORTABLE 0x01
#define CU_MEMHOSTREGISTER_DEVICEMAP 0x02
#define CU_JIT_OPTIMIZATION_LEVEL 7
#define CU_DEVICE_ATTRIBUTE_CLOCK_RATE 13

#define REGION_BYTES (64UL * 1024UL * 1024UL)
#define CHASE_SEED 0x1234abcdULL
#define BW_THREADS 256
#define BW_ACCESS_BYTES 16U
#define BW_PASSES 16U
#define LAT_STORE_ITERS 100000U
#define REPS 3
#define PTX_CAP 16384
#define ACCESS_CAP 8192
#define WARP_THREADS 32U
#define PTX_OPT_DEFAULT 4U
#define SCATTER_RECORD 656U
/* Remote slots start on a 128B GPU line, as in ascend-copy-bench. */
#define SCATTER_SLOT 768U
#define SCATTER_RECORDS 16384U
#define SCATTER_PASSES 16U
#define SCATTER_SEED 0x5ca77e5ULL
#define SCATTER_POISON 0x41
/* Larger than the 40MB A100 L2, so a pass evicts what the previous one cached. */
#define L2_FLUSH_BYTES (128UL * 1024UL * 1024UL)
#define PAGE_BYTES 4096U
/* Kept so old 656B page logs stay comparable. New runs sweep k_page_grains. */
#define PAGE_RECORD 656U
/* A100: 108 SMs, and at most 64 warps resident on one SM. */
#define PAGE_BW_WARPS (64U * 108U)
#define PAGE_BW_PASSES 4U
/* Leave room on the borrowed node. Mapping the whole node can reclaim the first page. */
#define PAGE_REGION_MB_DEFAULT 3072U
/* 4096B needs 8 warps, so one round covers 864 pages. 911 rounds cover 3072MiB once. */
#define PAGE_BW_ROUNDS (911U * 4U)
/* Higher levels may wait for the first load of a grain before issuing the next. */
#define PTX_OPT_IN_ORDER 1U

typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUevent;

static const unsigned int k_grains[] = {
	4, 8, 16, 32, 64, 128, 256, 512, 1024, 264, 656
};
static const char *k_bw_ops[] = { "rd", "wr", "rdwr" };
/* Peak bandwidth is the best result over these concurrency levels. */
static const unsigned int k_bw_blocks[] = { 16, 32, 64, 128, 256, 512 };
static const char *k_scatter_ops[] = { "h2d", "d2h" };
static const unsigned int k_scatter_warps[] = { 1, 4, 16, 64, 256, 1024, 2048, 4096 };
/* Page test grains. 264B and 656B are the non-power-of-two cases kept from earlier tests. */
static const unsigned int k_page_grains[] = {
	16, 64, 128, 256, 264, 512, 656, 1024, 2048, 4096
};

static void die(const char *msg)
{
	fprintf(stderr, "%s\n", msg);
	exit(1);
}

static unsigned int align_up(unsigned int value, unsigned int align)
{
	return (value + align - 1U) & ~(align - 1U);
}

/* Widest GPU instruction this grain uses. A100 needs 16B ops to be 16B aligned. */
static unsigned int access_align(unsigned int grain)
{
	if (grain >= 16U)
		return 16U;
	if (grain >= 8U)
		return 8U;
	return 4U;
}

/* Threads that share one grain, 16B each. */
static unsigned int grain_threads(unsigned int grain)
{
	unsigned int threads = (grain + 15U) / 16U;

	return threads > WARP_THREADS ? WARP_THREADS : threads;
}

/* Instructions the warp issues per grain. An 8B or 4B remainder needs its own. */
static unsigned int gpu_ops(unsigned int grain)
{
	unsigned int ops = (grain / 16U + WARP_THREADS - 1U) / WARP_THREADS;

	if (grain & 8U)
		ops++;
	if (grain & 4U)
		ops++;
	return ops;
}

/*
 * Slots stay at least one 64B line apart. Above 64B they start on a 128B GPU
 * line, so every grain covers as few lines as possible.
 */
static unsigned int lat_stride(unsigned int grain)
{
	return grain <= 64U ? 64U : align_up(grain, 128U);
}

static unsigned int traverse_stride(unsigned int grain)
{
	return align_up(grain, access_align(grain));
}

static int grain_supported(unsigned int grain)
{
	unsigned int i;

	for (i = 0; i < sizeof(k_grains) / sizeof(k_grains[0]); i++) {
		if (k_grains[i] == grain)
			return 1;
	}
	return 0;
}

static void cache_invalidate(void *addr, size_t len)
{
	uintptr_t start = (uintptr_t)addr & ~63UL;
	uintptr_t end = ((uintptr_t)addr + len + 63UL) & ~63UL;
	uintptr_t p;

#if defined(__aarch64__)
	for (p = start; p < end; p += 64)
		__asm__ volatile("dc civac, %0" :: "r"(p) : "memory");
	__asm__ volatile("dsb sy" ::: "memory");
#else
	(void)start;
	(void)end;
	(void)p;
	__sync_synchronize();
#endif
}

static int page_numa_node(void *addr)
{
	int status = -1;
	void *page = addr;

	if (syscall(SYS_move_pages, 0, 1, &page, NULL, &status, 0) != 0)
		return -1;
	return status;
}

static void *map_region(int numa_id, int local, size_t bytes)
{
	void *buf;
	unsigned long mask;
	int node;

	buf = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
		   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (buf == MAP_FAILED) {
		perror("mmap");
		exit(1);
	}
	if (!local) {
		if (numa_id < 0 || numa_id >= (int)(8 * sizeof(mask)))
			die("numa id out of range");
		mask = 1UL << numa_id;
		if (syscall(SYS_mbind, buf, bytes, MPOL_BIND, &mask,
			    8 * sizeof(mask), MPOL_MF_MOVE | MPOL_MF_STRICT) != 0) {
			perror("mbind");
			exit(1);
		}
	}
	/* Touch the first page before filling the rest, so the node check sees a resident page. */
	*(volatile unsigned char *)buf = 0;
	if (!local) {
		node = page_numa_node(buf);
		if (node < 0) {
			fprintf(stderr, "move_pages status=%d, first page is not resident\n", node);
			die("could not read the NUMA node of the first page");
		}
		printf("first page numa node=%d requested=%d\n", node, numa_id);
		if (node != numa_id)
			die("pages are not on the borrowed NUMA node");
	}
	memset(buf, 0, bytes);
	if (mlock(buf, bytes) != 0)
		perror("mlock warning");
	return buf;
}

static size_t page_region_bytes(void)
{
	const char *text = getenv("GPU_UBMEM_PAGE_MB");
	unsigned long mb = PAGE_REGION_MB_DEFAULT;
	size_t bytes;

	if (text && text[0]) {
		char *end = NULL;

		mb = strtoul(text, &end, 10);
		if (!end || *end || mb == 0)
			die("GPU_UBMEM_PAGE_MB must be a positive number of MiB");
	}
	bytes = (size_t)mb * 1024UL * 1024UL;
	if (bytes / PAGE_BYTES < PAGE_BW_WARPS)
		die("page region is smaller than 6912 pages");
	if (bytes / PAGE_BYTES > 0xffffffffUL)
		die("page region has too many pages");
	return bytes;
}

static unsigned long long rng_next(unsigned long long *state)
{
	*state = *state * 6364136223846793005ULL + 1ULL;
	return *state;
}

static void fill_chase(void *buf, unsigned int index_bytes, unsigned int stride, int random)
{
	unsigned int slots = (unsigned int)(REGION_BYTES / stride);
	unsigned int *order;
	unsigned int i;
	unsigned long long state = CHASE_SEED;
	unsigned char *base = buf;

	if (slots < 2U)
		die("region is too small for a chase");
	order = malloc(slots * sizeof(*order));
	if (!order)
		die("malloc chase order failed");
	for (i = 0; i < slots; i++)
		order[i] = i;
	if (random) {
		for (i = slots - 1; i > 0; i--) {
			unsigned int j = (unsigned int)(rng_next(&state) % (i + 1U));
			unsigned int tmp = order[i];

			order[i] = order[j];
			order[j] = tmp;
		}
	}

	memset(buf, 0, REGION_BYTES);
	for (i = 0; i < slots; i++) {
		unsigned int cur = order[i];
		unsigned int next = order[(i + 1U) % slots];
		unsigned char *slot = base + (size_t)cur * stride;

		if (index_bytes == 4U)
			*(unsigned int *)slot = next;
		else
			*(unsigned long long *)slot = next;
	}
	free(order);
	cache_invalidate(buf, REGION_BYTES);
}

static void fill_pattern(void *buf, unsigned long long magic)
{
	unsigned long long *words = buf;
	size_t count = REGION_BYTES / sizeof(*words);
	size_t i;

	for (i = 0; i < count; i++)
		words[i] = magic ^ (unsigned long long)i;
	cache_invalidate(buf, REGION_BYTES);
}

static size_t count_mismatch(const void *buf, unsigned long long magic)
{
	const unsigned long long *words = buf;
	size_t count = REGION_BYTES / sizeof(*words);
	size_t i;
	size_t bad = 0;

	for (i = 0; i < count; i++) {
		if (words[i] != (magic ^ (unsigned long long)i))
			bad++;
	}
	return bad;
}

static void *cuda;
static CUresult (*cuInit)(unsigned int);
static CUresult (*cuDeviceGet)(CUdevice *, int);
static CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
static CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
static CUresult (*cuCtxSetCurrent)(CUcontext);
static CUresult (*cuCtxSynchronize)(void);
static CUresult (*cuMemHostRegister)(void *, size_t, unsigned int);
static CUresult (*cuMemHostUnregister)(void *);
static CUresult (*cuMemHostGetDevicePointer)(CUdeviceptr *, void *, unsigned int);
static CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
static CUresult (*cuMemFree)(CUdeviceptr);
static CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
static CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
static CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, size_t);
static CUresult (*cuModuleLoadDataEx)(CUmodule *, const void *, unsigned int, int *, void **);
static CUresult (*cuModuleUnload)(CUmodule);
static CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
static CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
				  unsigned int, unsigned int, unsigned int,
				  unsigned int, void *, void **, void **);
static CUresult (*cuEventCreate)(CUevent *, unsigned int);
static CUresult (*cuEventRecord)(CUevent, void *);
static CUresult (*cuEventSynchronize)(CUevent);
static CUresult (*cuEventElapsedTime)(float *, CUevent, CUevent);
static CUresult (*cuEventDestroy)(CUevent);
static CUresult (*cuGetErrorName)(CUresult, const char **);

static void die_cu(const char *what, CUresult err)
{
	const char *name = "unknown";

	if (cuGetErrorName)
		cuGetErrorName(err, &name);
	fprintf(stderr, "%s failed: %s (%d)\n", what, name, err);
	exit(1);
}

static void *load_sym(const char *name)
{
	void *sym = dlsym(cuda, name);

	if (!sym) {
		fprintf(stderr, "missing symbol %s\n", name);
		exit(1);
	}
	return sym;
}

static CUdevice g_device;
static CUcontext g_ctx;
static int g_clock_khz;
static CUdeviceptr g_dev;
static void *g_host;

static void cuda_begin(void *host, size_t bytes)
{
	CUresult ret;

	cuda = dlopen("libcuda.so.1", RTLD_NOW);
	if (!cuda) {
		fprintf(stderr, "dlopen libcuda.so.1 failed: %s\n", dlerror());
		exit(1);
	}
	cuInit = load_sym("cuInit");
	cuDeviceGet = load_sym("cuDeviceGet");
	cuDeviceGetAttribute = load_sym("cuDeviceGetAttribute");
	cuDevicePrimaryCtxRetain = load_sym("cuDevicePrimaryCtxRetain");
	cuCtxSetCurrent = load_sym("cuCtxSetCurrent");
	cuCtxSynchronize = load_sym("cuCtxSynchronize");
	cuMemHostRegister = load_sym("cuMemHostRegister_v2");
	cuMemHostUnregister = load_sym("cuMemHostUnregister");
	cuMemHostGetDevicePointer = load_sym("cuMemHostGetDevicePointer_v2");
	cuMemAlloc = load_sym("cuMemAlloc_v2");
	cuMemFree = load_sym("cuMemFree_v2");
	cuMemcpyDtoH = load_sym("cuMemcpyDtoH_v2");
	cuMemcpyHtoD = load_sym("cuMemcpyHtoD_v2");
	cuMemsetD8 = load_sym("cuMemsetD8_v2");
	cuModuleLoadDataEx = load_sym("cuModuleLoadDataEx");
	cuModuleUnload = load_sym("cuModuleUnload");
	cuModuleGetFunction = load_sym("cuModuleGetFunction");
	cuLaunchKernel = load_sym("cuLaunchKernel");
	cuEventCreate = load_sym("cuEventCreate");
	cuEventRecord = load_sym("cuEventRecord");
	cuEventSynchronize = load_sym("cuEventSynchronize");
	cuEventElapsedTime = load_sym("cuEventElapsedTime");
	cuEventDestroy = load_sym("cuEventDestroy_v2");
	cuGetErrorName = load_sym("cuGetErrorName");

	ret = cuInit(0);
	if (ret)
		die_cu("cuInit", ret);
	ret = cuDeviceGet(&g_device, 0);
	if (ret)
		die_cu("cuDeviceGet", ret);
	ret = cuDeviceGetAttribute(&g_clock_khz, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, g_device);
	if (ret)
		die_cu("clock rate", ret);
	ret = cuDevicePrimaryCtxRetain(&g_ctx, g_device);
	if (ret)
		die_cu("ctx retain", ret);
	ret = cuCtxSetCurrent(g_ctx);
	if (ret)
		die_cu("ctx set", ret);
	ret = cuMemHostRegister(host, bytes,
				CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP);
	if (ret)
		die_cu("cuMemHostRegister", ret);
	ret = cuMemHostGetDevicePointer(&g_dev, host, 0);
	if (ret)
		die_cu("cuMemHostGetDevicePointer", ret);
	printf("cuda clock_khz=%d device_ptr=0x%llx\n", g_clock_khz, g_dev);
	g_host = host;
}

static void cuda_end(void)
{
	cuMemHostUnregister(g_host);
}

static void maybe_dump_ptx(const char *ptx)
{
	if (getenv("GPU_UBMEM_DUMP_PTX"))
		fprintf(stderr, "%s\n", ptx);
}

/* opt_level is the driver's PTX optimization level, 0 to 4. */
static CUmodule load_ptx(const char *ptx, unsigned int opt_level)
{
	int options[] = { CU_JIT_OPTIMIZATION_LEVEL };
	void *values[] = { (void *)(uintptr_t)opt_level };
	CUmodule module;
	CUresult ret;

	maybe_dump_ptx(ptx);
	ret = cuModuleLoadDataEx(&module, ptx, 1, options, values);
	if (ret)
		die_cu("cuModuleLoadDataEx", ret);
	return module;
}

static void launch(CUfunction fn, unsigned int blocks, unsigned int threads, void **args)
{
	CUresult ret = cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, NULL, args, NULL);

	if (ret)
		die_cu("cuLaunchKernel", ret);
}

static void append_ptx(char *dst, size_t dst_size, const char *text)
{
	size_t used = strlen(dst);
	size_t add = strlen(text);

	if (used + add + 1U > dst_size)
		die("PTX buffer overflow");
	memcpy(dst + used, text, add + 1U);
}

/*
 * One instruction of the warp. The first `count` threads take width bytes each,
 * or only thread `only` does when it is not negative. %rd7 is the thread's own
 * address, 16B per thread from the start of the grain.
 */
static void emit_piece(char *dst, size_t dst_size, const char *text, unsigned int off,
		       unsigned int threads, unsigned int count, int only)
{
	char line[192];

	if (only >= 0 && threads > 1U)
		snprintf(line, sizeof(line), " setp.eq.u32 %%q, %%r7, %d;\n @%%q", only);
	else if (only < 0 && count < threads)
		snprintf(line, sizeof(line), " setp.lt.u32 %%q, %%r7, %u;\n @%%q", count);
	else
		line[0] = '\0';
	append_ptx(dst, dst_size, line);
	snprintf(line, sizeof(line), text, off);
	append_ptx(dst, dst_size, line);
}

/*
 * Emit all pieces of a grain. Pieces are issued back to back, so they are in
 * flight together.
 */
static void emit_pieces(char *dst, size_t dst_size, unsigned int grain, int write)
{
	unsigned int threads = grain_threads(grain);
	unsigned int full = grain / 16U;
	unsigned int off = 0;
	unsigned int word = 0;
	int last = (int)(full % WARP_THREADS);
	char text[128];

	for (; full > 0U; off += 16U * WARP_THREADS, word += 2U) {
		unsigned int count = full > WARP_THREADS ? WARP_THREADS : full;

		if (write)
			snprintf(text, sizeof(text),
				 " st.global.v2.u64 [%%rd7+%%u], {%%rd8, %%rd9};\n");
		else
			snprintf(text, sizeof(text),
				 " ld.global.v2.u64 {%%v%u, %%v%u}, [%%rd7+%%u];\n",
				 word, word + 1U);
		emit_piece(dst, dst_size, text, off, threads, count, -1);
		full -= count;
	}
	/* The remainder follows the last 16B piece, in the next thread. */
	off = grain / 16U / WARP_THREADS * 16U * WARP_THREADS;
	if (grain & 8U) {
		if (write)
			snprintf(text, sizeof(text), " st.global.u64 [%%rd7+%%u], %%rd8;\n");
		else
			snprintf(text, sizeof(text), " ld.global.u64 %%v%u, [%%rd7+%%u];\n", word);
		emit_piece(dst, dst_size, text, off, threads, 1U, last);
		word++;
		off += 8U;
	}
	if (grain & 4U) {
		if (write)
			snprintf(text, sizeof(text), " st.global.u32 [%%rd7+%%u], %%r8;\n");
		else
			snprintf(text, sizeof(text), " ld.global.u32 %%r9, [%%rd7+%%u];\n");
		emit_piece(dst, dst_size, text, off, threads, 1U, last);
	}
}

/*
 * Load the grain at %rd5 and leave its first word in %r6 of every thread.
 *
 * A warp waits for a load until all of its threads have their data, and %r6 is
 * shared only after each thread summed what it loaded, so nothing that uses %r6
 * can start before the whole grain has arrived. The loads are not volatile:
 * volatile makes A100 complete one 32B sector at a time.
 */
static void emit_load(char *dst, size_t dst_size, unsigned int grain)
{
	unsigned int threads = grain_threads(grain);
	unsigned int words = 2U * ((grain / 16U + WARP_THREADS - 1U) / WARP_THREADS) +
			     ((grain & 8U) ? 1U : 0U);
	char line[128];
	unsigned int i;

	append_ptx(dst, dst_size, " add.u64 %rd7, %rd5, %rd12;\n mov.u32 %r9, 0;\n");
	/* A thread that skips a piece adds 0 for it. */
	for (i = 0; i < words; i++) {
		snprintf(line, sizeof(line), " mov.u64 %%v%u, 0;\n", i);
		append_ptx(dst, dst_size, line);
	}
	emit_pieces(dst, dst_size, grain, 0);
	append_ptx(dst, dst_size, " cvt.u64.u32 %rd6, %r9;\n");
	for (i = 0; i < words; i++) {
		snprintf(line, sizeof(line), " add.u64 %%rd6, %%rd6, %%v%u;\n", i);
		append_ptx(dst, dst_size, line);
	}
	append_ptx(dst, dst_size,
		   " add.u64 %rd4, %rd4, %rd6;\n"
		   " cvt.u32.u64 %r6, %rd6;\n");
	if (threads > 1U) {
		snprintf(line, sizeof(line), " shfl.sync.idx.b32 %%r6, %%r6, 0, 31, 0x%x;\n",
			 threads == WARP_THREADS ? 0xffffffffU : (1U << threads) - 1U);
		append_ptx(dst, dst_size, line);
	}
}

/*
 * Store the grain at %rd5, after emit_load. The values are derived from %r6, so
 * no store can be issued before the whole load has returned.
 */
static void emit_store(char *dst, size_t dst_size, unsigned int grain)
{
	append_ptx(dst, dst_size,
		   " cvt.u64.u32 %rd8, %r6;\n"
		   " add.u64 %rd9, %rd8, 0x53544f5245000001;\n"
		   " add.u64 %rd8, %rd8, 0x53544f5245000000;\n"
		   " cvt.u32.u64 %r8, %rd8;\n");
	emit_pieces(dst, dst_size, grain, 1);
}

static void finish_snprintf(int n, size_t cap)
{
	if (n < 0 || (size_t)n >= cap)
		die("PTX text was truncated");
}

/*
 * A timed loop: load the grain at index %r3, then run `step`, which sets the
 * next index from %r6. Every thread of the warp runs the same loop.
 */
static void build_step_ptx(char *ptx, size_t ptx_size, const char *entry,
			   unsigned int grain, const char *step)
{
	char load[ACCESS_CAP];
	int n;

	load[0] = '\0';
	emit_load(load, sizeof(load), grain);
	n = snprintf(ptx, ptx_size,
		     ".version 8.3\n.target sm_80\n.address_size 64\n"
		     ".visible .entry %s(.param .u64 base, .param .u32 stride,"
		     " .param .u32 steps, .param .u64 cycles, .param .u64 sink)\n{\n"
		     " .reg .u64 %%rd<14>;\n .reg .u64 %%v<8>;\n .reg .u32 %%r<10>;\n"
		     " .reg .pred %%p;\n .reg .pred %%q;\n"
		     " ld.param.u64 %%rd1, [base];\n"
		     " ld.param.u32 %%r1, [stride];\n"
		     " ld.param.u32 %%r2, [steps];\n"
		     " ld.param.u64 %%rd2, [cycles];\n"
		     " ld.param.u64 %%rd3, [sink];\n"
		     " mov.u32 %%r7, %%tid.x;\n"
		     " mul.wide.u32 %%rd12, %%r7, 16;\n"
		     " mul.wide.u32 %%rd13, %%r7, 8;\n"
		     " add.u64 %%rd3, %%rd3, %%rd13;\n"
		     " mov.u32 %%r3, 0;\n"
		     " mov.u64 %%rd4, 0;\n"
		     " mov.u64 %%rd10, %%clock64;\n"
		     "loop:\n"
		     " mul.wide.u32 %%rd5, %%r3, %%r1;\n"
		     " add.u64 %%rd5, %%rd1, %%rd5;\n"
		     "%s"
		     "%s"
		     " sub.u32 %%r2, %%r2, 1;\n"
		     " setp.ne.u32 %%p, %%r2, 0;\n"
		     " @%%p bra loop;\n"
		     " mov.u64 %%rd11, %%clock64;\n"
		     " sub.u64 %%rd11, %%rd11, %%rd10;\n"
		     " setp.eq.u32 %%q, %%r7, 0;\n"
		     " @%%q st.global.u64 [%%rd2], %%rd11;\n"
		     /* Every thread's sum is observable, so no load can be dropped. */
		     " st.global.u64 [%%rd3], %%rd4;\n"
		     " ret;\n}\n",
		     entry, load, step);
	finish_snprintf(n, ptx_size);
}

static void build_lat_rd_ptx(char *ptx, size_t ptx_size, unsigned int grain)
{
	build_step_ptx(ptx, ptx_size, "lat_rd", grain, " mov.u32 %r3, %r6;\n");
}

/* The chase needs an 8B index, because the 4B store would overwrite part of it. */
static unsigned int lat_wr_chase_grain(unsigned int grain)
{
	return grain == 4U ? 8U : grain;
}

static void build_lat_wr_ptx(char *ptx, size_t ptx_size, unsigned int grain)
{
	char step[ACCESS_CAP];

	step[0] = '\0';
	append_ptx(step, sizeof(step), " mov.u32 %r3, %r6;\n");
	emit_store(step, sizeof(step), grain);
	append_ptx(step, sizeof(step), " membar.sys;\n");
	build_step_ptx(ptx, ptx_size, "lat_wr", lat_wr_chase_grain(grain), step);
}

/* The region is all zero. Adding %r6 makes the next access wait for the data. */
static void build_traverse_ptx(char *ptx, size_t ptx_size, unsigned int grain)
{
	build_step_ptx(ptx, ptx_size, "traverse", grain,
		       " add.u32 %r3, %r3, 1;\n"
		       " add.u32 %r3, %r3, %r6;\n");
}

/*
 * Thread i owns 16B unit i, so the 32 threads of a warp cover 512 contiguous
 * bytes and every request carries a full 128B line. Giving each thread its own
 * large block instead would leave 16B per line and measure the request rate.
 */
static void build_bw_ptx(char *ptx, size_t ptx_size, const char *op)
{
	const char *body;
	int n;

	if (strcmp(op, "rd") == 0)
		body = " ld.global.ca.v2.u64 {%rd6, %rd7}, [%rd5];\n"
		       " add.u64 %rd4, %rd4, %rd6;\n"
		       " add.u64 %rd4, %rd4, %rd7;\n";
	else if (strcmp(op, "wr") == 0)
		body = " st.global.v2.u64 [%rd5], {%rd8, %rd9};\n";
	else
		body = " ld.global.ca.v2.u64 {%rd6, %rd7}, [%rd5];\n"
		       " add.u64 %rd6, %rd6, 1;\n"
		       " add.u64 %rd7, %rd7, 1;\n"
		       " st.global.v2.u64 [%rd5], {%rd6, %rd7};\n";

	n = snprintf(ptx, ptx_size,
		     ".version 8.3\n.target sm_80\n.address_size 64\n"
		     ".visible .entry bw(.param .u64 base, .param .u32 units,"
		     " .param .u64 sink)\n{\n"
		     " .reg .u64 %%rd<10>;\n .reg .u32 %%r<7>;\n .reg .pred %%p;\n"
		     " ld.param.u64 %%rd1, [base];\n"
		     " ld.param.u32 %%r1, [units];\n"
		     " ld.param.u64 %%rd3, [sink];\n"
		     " mov.u32 %%r2, %%ctaid.x;\n"
		     " mov.u32 %%r3, %%ntid.x;\n"
		     " mov.u32 %%r4, %%tid.x;\n"
		     " mad.lo.u32 %%r5, %%r2, %%r3, %%r4;\n"
		     " mov.u32 %%r6, %%nctaid.x;\n"
		     " mul.lo.u32 %%r6, %%r6, %%r3;\n"
		     " mov.u64 %%rd4, 0;\n"
		     " mov.u64 %%rd8, 0x9e3779b97f4a7c15;\n"
		     " mov.u64 %%rd9, 0x517cc1b727220a95;\n"
		     "loop:\n"
		     " setp.ge.u32 %%p, %%r5, %%r1;\n"
		     " @%%p bra done;\n"
		     " mul.wide.u32 %%rd5, %%r5, %u;\n"
		     " add.u64 %%rd5, %%rd1, %%rd5;\n"
		     "%s"
		     " add.u32 %%r5, %%r5, %%r6;\n"
		     " bra loop;\n"
		     "done:\n"
		     /* Every thread's sum is observable, so no load can be dropped. */
		     " setp.eq.u64 %%p, %%rd4, 0x5af3107a4000beef;\n"
		     " @%%p st.global.u64 [%%rd3], %%rd4;\n"
		     " ret;\n}\n",
		     BW_ACCESS_BYTES, body);
	finish_snprintf(n, ptx_size);
}

static void build_check_ptx(char *ptx, size_t ptx_size, int write)
{
	int n = snprintf(ptx, ptx_size,
			 ".version 8.3\n.target sm_80\n.address_size 64\n"
			 ".visible .entry check(.param .u64 base, .param .u64 words,"
			 " .param .u64 magic, .param .u64 bad)\n{\n"
			 " .reg .u64 %%rd<10>;\n .reg .u32 %%r<8>;\n .reg .pred %%p;\n"
			 " ld.param.u64 %%rd1, [base];\n"
			 " ld.param.u64 %%rd2, [words];\n"
			 " ld.param.u64 %%rd3, [magic];\n"
			 " ld.param.u64 %%rd4, [bad];\n"
			 " mov.u32 %%r1, %%ctaid.x;\n"
			 " mov.u32 %%r2, %%ntid.x;\n"
			 " mov.u32 %%r3, %%tid.x;\n"
			 " mad.lo.u32 %%r4, %%r1, %%r2, %%r3;\n"
			 " cvt.u64.u32 %%rd5, %%r4;\n"
			 " mov.u32 %%r5, %%nctaid.x;\n"
			 " mul.lo.u32 %%r5, %%r5, %%r2;\n"
			 " cvt.u64.u32 %%rd6, %%r5;\n"
			 " mov.u64 %%rd7, 0;\n"
			 "loop:\n"
			 " setp.ge.u64 %%p, %%rd5, %%rd2;\n"
			 " @%%p bra done;\n"
			 " shl.b64 %%rd8, %%rd5, 3;\n"
			 " add.u64 %%rd8, %%rd1, %%rd8;\n"
			 " xor.b64 %%rd9, %%rd3, %%rd5;\n"
			 "%s"
			 " add.u64 %%rd5, %%rd5, %%rd6;\n"
			 " bra loop;\n"
			 "done:\n"
			 " atom.global.add.u64 %%rd0, [%%rd4], %%rd7;\n"
			 " ret;\n}\n",
			 write ? " st.global.wb.u64 [%rd8], %rd9;\n"
			       : " ld.global.cv.u64 %rd0, [%rd8];\n"
				 " setp.ne.u64 %p, %rd0, %rd9;\n"
				 " @%p add.u64 %rd7, %rd7, 1;\n");
	finish_snprintf(n, ptx_size);
}

/*
 * Warp w copies records w, w + warps, ... Lane i takes 16B unit i of the
 * record, so the first instruction moves 512B and the second the rest. Each
 * pair is {source offset, destination offset}, both in bytes.
 */
static void build_scatter_ptx(char *ptx, size_t ptx_size)
{
	unsigned int units = SCATTER_RECORD / 16U;
	unsigned int rest = units % WARP_THREADS;
	char tail[256];
	int n;

	tail[0] = '\0';
	if (rest) {
		n = snprintf(tail, sizeof(tail),
			     " @%%q ld.global.v2.u64 {%%rd12, %%rd13}, [%%rd8+%u];\n"
			     " st.global.v2.u64 [%%rd9], {%%rd10, %%rd11};\n"
			     " @%%q st.global.v2.u64 [%%rd9+%u], {%%rd12, %%rd13};\n",
			     16U * WARP_THREADS, 16U * WARP_THREADS);
		finish_snprintf(n, sizeof(tail));
	} else {
		snprintf(tail, sizeof(tail), " st.global.v2.u64 [%%rd9], {%%rd10, %%rd11};\n");
	}
	n = snprintf(ptx, ptx_size,
		     ".version 8.3\n.target sm_80\n.address_size 64\n"
		     ".visible .entry scatter(.param .u64 src, .param .u64 dst,"
		     " .param .u64 pairs, .param .u32 count)\n{\n"
		     " .reg .u64 %%rd<14>;\n .reg .u32 %%r<8>;\n .reg .pred %%p;\n .reg .pred %%q;\n"
		     " ld.param.u64 %%rd1, [src];\n"
		     " ld.param.u64 %%rd2, [dst];\n"
		     " ld.param.u64 %%rd3, [pairs];\n"
		     " ld.param.u32 %%r1, [count];\n"
		     " mov.u32 %%r2, %%tid.x;\n"
		     " and.b32 %%r3, %%r2, 31;\n"
		     " mov.u32 %%r4, %%ctaid.x;\n"
		     " mov.u32 %%r5, %%ntid.x;\n"
		     " mad.lo.u32 %%r6, %%r4, %%r5, %%r2;\n"
		     " shr.u32 %%r6, %%r6, 5;\n"
		     " mov.u32 %%r7, %%nctaid.x;\n"
		     " mul.lo.u32 %%r7, %%r7, %%r5;\n"
		     " shr.u32 %%r7, %%r7, 5;\n"
		     " mul.wide.u32 %%rd4, %%r3, 16;\n"
		     " setp.lt.u32 %%q, %%r3, %u;\n"
		     "loop:\n"
		     " setp.ge.u32 %%p, %%r6, %%r1;\n"
		     " @%%p bra done;\n"
		     " mul.wide.u32 %%rd5, %%r6, 16;\n"
		     " add.u64 %%rd5, %%rd3, %%rd5;\n"
		     " ld.global.nc.v2.u64 {%%rd6, %%rd7}, [%%rd5];\n"
		     " add.u64 %%rd8, %%rd1, %%rd6;\n"
		     " add.u64 %%rd8, %%rd8, %%rd4;\n"
		     " add.u64 %%rd9, %%rd2, %%rd7;\n"
		     " add.u64 %%rd9, %%rd9, %%rd4;\n"
		     " ld.global.v2.u64 {%%rd10, %%rd11}, [%%rd8];\n"
		     "%s"
		     " add.u32 %%r6, %%r6, %%r7;\n"
		     " bra loop;\n"
		     "done:\n"
		     " ret;\n}\n",
		     rest, tail);
	finish_snprintf(n, ptx_size);
}

static double cycles_to_ns(unsigned long long cycles, unsigned int steps)
{
	return (double)cycles * 1e6 / (double)g_clock_khz / (double)steps;
}

static double median3(double a, double b, double c)
{
	if (a > b) {
		double t = a;
		a = b;
		b = t;
	}
	if (b > c) {
		double t = b;
		b = c;
		c = t;
	}
	if (a > b) {
		double t = a;
		a = b;
		b = t;
	}
	return b;
}

static unsigned long long run_cycle_kernel(const char *ptx, const char *entry,
					   unsigned int threads, unsigned int stride,
					   unsigned int steps)
{
	CUmodule module = load_ptx(ptx, PTX_OPT_IN_ORDER);
	CUfunction fn;
	CUdeviceptr cycles_dev = 0;
	CUdeviceptr sink_dev = 0;
	CUresult ret;
	unsigned long long cycles = 0;
	void *args[5];

	ret = cuModuleGetFunction(&fn, module, entry);
	if (ret)
		die_cu(entry, ret);
	ret = cuMemAlloc(&cycles_dev, sizeof(cycles));
	if (ret)
		die_cu("alloc cycles", ret);
	ret = cuMemAlloc(&sink_dev, WARP_THREADS * sizeof(unsigned long long));
	if (ret)
		die_cu("alloc sink", ret);
	args[0] = &g_dev;
	args[1] = &stride;
	args[2] = &steps;
	args[3] = &cycles_dev;
	args[4] = &sink_dev;
	launch(fn, 1, threads, args);
	ret = cuCtxSynchronize();
	if (ret)
		die_cu("sync", ret);
	ret = cuMemcpyDtoH(&cycles, cycles_dev, sizeof(cycles));
	if (ret)
		die_cu("copy cycles", ret);
	cuMemFree(sink_dev);
	cuMemFree(cycles_dev);
	cuModuleUnload(module);
	return cycles;
}

static int run_check(void)
{
	char ptx[4096];
	CUmodule module;
	CUfunction fn;
	CUdeviceptr bad_dev = 0;
	CUresult ret;
	unsigned long long words = REGION_BYTES / sizeof(unsigned long long);
	unsigned long long magic = 0x4350554d454d3031ULL;
	unsigned long long bad = 0;
	void *args[4];

	fill_pattern(g_host, magic);
	build_check_ptx(ptx, sizeof(ptx), 0);
	module = load_ptx(ptx, PTX_OPT_DEFAULT);
	ret = cuModuleGetFunction(&fn, module, "check");
	if (ret)
		die_cu("check", ret);
	ret = cuMemAlloc(&bad_dev, sizeof(bad));
	if (ret)
		die_cu("alloc bad", ret);
	ret = cuMemsetD8(bad_dev, 0, sizeof(bad));
	if (ret)
		die_cu("clear bad", ret);
	args[0] = &g_dev;
	args[1] = &words;
	args[2] = &magic;
	args[3] = &bad_dev;
	launch(fn, 128, 256, args);
	ret = cuCtxSynchronize();
	if (ret)
		die_cu("sync", ret);
	ret = cuMemcpyDtoH(&bad, bad_dev, sizeof(bad));
	if (ret)
		die_cu("copy bad", ret);
	printf("check gpu_read bad_words=%llu\n", bad);
	cuModuleUnload(module);
	if (bad)
		return 1;

	magic = 0x4750555752495445ULL;
	build_check_ptx(ptx, sizeof(ptx), 1);
	module = load_ptx(ptx, PTX_OPT_DEFAULT);
	ret = cuModuleGetFunction(&fn, module, "check");
	if (ret)
		die_cu("check write", ret);
	args[2] = &magic;
	launch(fn, 128, 256, args);
	ret = cuCtxSynchronize();
	if (ret)
		die_cu("sync", ret);
	cuModuleUnload(module);
	cuMemFree(bad_dev);
	cache_invalidate(g_host, REGION_BYTES);
	bad = count_mismatch(g_host, magic);
	printf("check gpu_write bad_words=%llu\n", (unsigned long long)bad);
	return bad ? 1 : 0;
}

static void run_lat_rd(unsigned int grain, int random)
{
	char ptx[PTX_CAP];
	unsigned int threads = grain_threads(grain);
	unsigned int stride = lat_stride(grain);
	unsigned int steps = (unsigned int)(REGION_BYTES / stride);
	unsigned int rep;
	double ns[REPS];

	fill_chase(g_host, grain == 4U ? 4U : 8U, stride, random);
	build_lat_rd_ptx(ptx, sizeof(ptx), grain);
	(void)run_cycle_kernel(ptx, "lat_rd", threads, stride, steps);
	for (rep = 0; rep < REPS; rep++) {
		unsigned long long cycles = run_cycle_kernel(ptx, "lat_rd", threads, stride, steps);

		ns[rep] = cycles_to_ns(cycles, steps);
	}
	printf("lat_rd grain=%u threads=%u gpu_ops=%u stride=%u order=%s ns=%.2f steps=%u\n",
	       grain, threads, gpu_ops(grain), stride, random ? "random" : "seq",
	       median3(ns[0], ns[1], ns[2]), steps);
}

/*
 * Every run starts from a freshly written, flushed chain, so the write run and
 * the read run it is compared with see the same memory state and steps.
 */
static double lat_wr_run_ns(const char *ptx, const char *entry, unsigned int threads,
			    unsigned int stride, unsigned int steps, int random)
{
	fill_chase(g_host, 8U, stride, random);
	return cycles_to_ns(run_cycle_kernel(ptx, entry, threads, stride, steps), steps);
}

static void run_lat_wr(unsigned int grain, int random)
{
	char ptx_wr[PTX_CAP];
	char ptx_rd[PTX_CAP];
	unsigned int threads = grain_threads(grain);
	unsigned int stride = lat_stride(grain);
	unsigned int steps = LAT_STORE_ITERS;
	unsigned int slots = (unsigned int)(REGION_BYTES / stride);
	unsigned int rep;
	double raw[REPS];
	double rd[REPS];
	double diff[REPS];

	if (steps > slots)
		steps = slots;
	build_lat_wr_ptx(ptx_wr, sizeof(ptx_wr), grain);
	build_lat_rd_ptx(ptx_rd, sizeof(ptx_rd), lat_wr_chase_grain(grain));

	(void)lat_wr_run_ns(ptx_wr, "lat_wr", threads, stride, steps, random);
	(void)lat_wr_run_ns(ptx_rd, "lat_rd", threads, stride, steps, random);

	for (rep = 0; rep < REPS; rep++) {
		raw[rep] = lat_wr_run_ns(ptx_wr, "lat_wr", threads, stride, steps, random);
		rd[rep] = lat_wr_run_ns(ptx_rd, "lat_rd", threads, stride, steps, random);
		diff[rep] = raw[rep] - rd[rep];
	}
	printf("lat_wr grain=%u threads=%u gpu_ops=%u stride=%u order=%s raw_ns=%.2f rd_ns=%.2f ns=%.2f steps=%u\n",
	       grain, threads, gpu_ops(grain), stride, random ? "random" : "seq",
	       median3(raw[0], raw[1], raw[2]),
	       median3(rd[0], rd[1], rd[2]),
	       median3(diff[0], diff[1], diff[2]),
	       steps);
}

static void run_traverse(unsigned int grain)
{
	char ptx[PTX_CAP];
	unsigned int threads = grain_threads(grain);
	unsigned int stride = traverse_stride(grain);
	unsigned int steps = (unsigned int)(REGION_BYTES / stride);
	unsigned int rep;
	double total_us[REPS];
	double ns[REPS];

	memset(g_host, 0, REGION_BYTES);
	cache_invalidate(g_host, REGION_BYTES);
	build_traverse_ptx(ptx, sizeof(ptx), grain);
	(void)run_cycle_kernel(ptx, "traverse", threads, stride, steps);
	for (rep = 0; rep < REPS; rep++) {
		unsigned long long cycles = run_cycle_kernel(ptx, "traverse", threads, stride, steps);

		total_us[rep] = (double)cycles * 1e3 / (double)g_clock_khz;
		ns[rep] = cycles_to_ns(cycles, steps);
	}
	printf("traverse grain=%u threads=%u gpu_ops=%u stride=%u total_us=%.2f ns_per_access=%.2f steps=%u\n",
	       grain, threads, gpu_ops(grain), stride,
	       median3(total_us[0], total_us[1], total_us[2]),
	       median3(ns[0], ns[1], ns[2]), steps);
}

static double time_bw(CUfunction fn, unsigned int blocks, void **args,
		      CUevent start, CUevent stop)
{
	unsigned int pass;
	float ms = 0.f;
	CUresult ret;

	ret = cuEventRecord(start, NULL);
	if (ret)
		die_cu("record", ret);
	for (pass = 0; pass < BW_PASSES; pass++)
		launch(fn, blocks, BW_THREADS, args);
	ret = cuEventRecord(stop, NULL);
	if (ret)
		die_cu("record", ret);
	ret = cuEventSynchronize(stop);
	if (ret)
		die_cu("event sync", ret);
	ret = cuEventElapsedTime(&ms, start, stop);
	if (ret)
		die_cu("elapsed", ret);
	if (ms <= 0.f)
		die("bandwidth timer returned zero");
	return (double)ms;
}

static void run_bw(const char *op)
{
	char ptx[PTX_CAP];
	unsigned int units = (unsigned int)(REGION_BYTES / BW_ACCESS_BYTES);
	unsigned int best_blocks = 0;
	unsigned int i;
	unsigned int rep;
	CUmodule module;
	CUfunction fn;
	CUdeviceptr sink_dev = 0;
	CUevent start;
	CUevent stop;
	CUresult ret;
	void *args[3];
	double bytes = (double)REGION_BYTES * BW_PASSES;
	double best = 0.0;

	if (strcmp(op, "rdwr") == 0)
		bytes *= 2.0;
	fill_pattern(g_host, 0x42574d454d55424dULL);
	build_bw_ptx(ptx, sizeof(ptx), op);
	module = load_ptx(ptx, PTX_OPT_DEFAULT);
	ret = cuModuleGetFunction(&fn, module, "bw");
	if (ret)
		die_cu("bw", ret);
	ret = cuMemAlloc(&sink_dev, sizeof(unsigned long long));
	if (ret)
		die_cu("alloc sink", ret);
	ret = cuEventCreate(&start, 0);
	if (ret)
		die_cu("event", ret);
	ret = cuEventCreate(&stop, 0);
	if (ret)
		die_cu("event", ret);
	args[0] = &g_dev;
	args[1] = &units;
	args[2] = &sink_dev;

	for (i = 0; i < sizeof(k_bw_blocks) / sizeof(k_bw_blocks[0]); i++) {
		double mbps[REPS];
		double mid;

		(void)time_bw(fn, k_bw_blocks[i], args, start, stop);
		for (rep = 0; rep < REPS; rep++)
			mbps[rep] = bytes / 1e3 /
				    time_bw(fn, k_bw_blocks[i], args, start, stop);
		mid = median3(mbps[0], mbps[1], mbps[2]);
		if (mid > best) {
			best = mid;
			best_blocks = k_bw_blocks[i];
		}
	}
	printf("bw op=%s max_MBps=%.2f threads=%u\n",
	       op, best, best_blocks * BW_THREADS);

	cuEventDestroy(start);
	cuEventDestroy(stop);
	cuMemFree(sink_dev);
	cuModuleUnload(module);
}

static void run_bw_all(void)
{
	unsigned int i;

	for (i = 0; i < sizeof(k_bw_ops) / sizeof(k_bw_ops[0]); i++)
		run_bw(k_bw_ops[i]);
}

static unsigned char scatter_byte(unsigned int slot, unsigned int col)
{
	return (unsigned char)(slot * 131U + (slot >> 8) + col * 17U);
}

/* Every slot holds its own record; the bytes after the record are poison. */
static void fill_scatter_source(unsigned char *buf)
{
	unsigned int slots = (unsigned int)(REGION_BYTES / SCATTER_SLOT);
	unsigned int slot;
	unsigned int col;

	memset(buf, SCATTER_POISON, REGION_BYTES);
	for (slot = 0; slot < slots; slot++)
		for (col = 0; col < SCATTER_RECORD; col++)
			buf[(size_t)slot * SCATTER_SLOT + col] = scatter_byte(slot, col);
}

/* The first `count` slots of a random order, so no slot is used twice. */
static void pick_slots(unsigned int *out, unsigned int count, unsigned long long seed)
{
	unsigned int slots = (unsigned int)(REGION_BYTES / SCATTER_SLOT);
	unsigned int *order = malloc(slots * sizeof(*order));
	unsigned long long state = seed;
	unsigned int i;

	if (!order)
		die("malloc slot order failed");
	for (i = 0; i < slots; i++)
		order[i] = i;
	for (i = 0; i < count; i++) {
		unsigned int j = i + (unsigned int)(rng_next(&state) % (slots - i));
		unsigned int tmp = order[i];

		order[i] = order[j];
		order[j] = tmp;
		out[i] = order[i];
	}
	free(order);
}

static size_t count_diff(const unsigned char *got, const unsigned char *want, size_t len)
{
	size_t bad = 0;
	size_t i;

	for (i = 0; i < len; i++)
		bad += got[i] != want[i];
	return bad;
}

struct scatter_ctx {
	int d2h;
	CUfunction fn;
	CUdeviceptr gpu;
	CUdeviceptr pairs;
	CUdeviceptr flush;
	CUevent start;
	CUevent stop;
	unsigned char *source;
	unsigned char *expected;
	unsigned char *readback;
	void *args[4];
};

static void scatter_poison_dst(struct scatter_ctx *c)
{
	CUresult ret;

	if (c->d2h) {
		memset(g_host, SCATTER_POISON, REGION_BYTES);
		cache_invalidate(g_host, REGION_BYTES);
		return;
	}
	ret = cuMemsetD8(c->gpu, SCATTER_POISON, REGION_BYTES);
	if (ret)
		die_cu("poison gpu", ret);
}

/* Bytes that differ from what the copies must leave, on both sides. */
static size_t scatter_verify(struct scatter_ctx *c)
{
	CUresult ret = cuMemcpyDtoH(c->readback, c->gpu, REGION_BYTES);

	if (ret)
		die_cu("read back gpu", ret);
	cache_invalidate(g_host, REGION_BYTES);
	if (c->d2h)
		return count_diff(g_host, c->expected, REGION_BYTES) +
		       count_diff(c->readback, c->source, REGION_BYTES);
	return count_diff(c->readback, c->expected, REGION_BYTES) +
	       count_diff(g_host, c->source, REGION_BYTES);
}

/*
 * One timed pass over all records. The L2 is flushed first, outside the
 * timing, so no record is served from what an earlier pass left there.
 */
static double scatter_pass_ms(struct scatter_ctx *c, unsigned int warps)
{
	unsigned int threads = warps < 8U ? warps * WARP_THREADS : 8U * WARP_THREADS;
	unsigned int blocks = warps < 8U ? 1U : warps / 8U;
	float ms = 0.f;
	CUresult ret;

	ret = cuMemsetD8(c->flush, (unsigned char)warps, L2_FLUSH_BYTES);
	if (ret)
		die_cu("flush l2", ret);
	ret = cuEventRecord(c->start, NULL);
	if (ret)
		die_cu("record", ret);
	launch(c->fn, blocks, threads, c->args);
	ret = cuEventRecord(c->stop, NULL);
	if (ret)
		die_cu("record", ret);
	ret = cuEventSynchronize(c->stop);
	if (ret)
		die_cu("event sync", ret);
	ret = cuEventElapsedTime(&ms, c->start, c->stop);
	if (ret)
		die_cu("elapsed", ret);
	if (ms <= 0.f)
		die("scatter timer returned zero");
	return (double)ms;
}

static void run_scatter(const char *op)
{
	char ptx[PTX_CAP];
	struct scatter_ctx c;
	unsigned int *remote = malloc(SCATTER_RECORDS * sizeof(*remote));
	unsigned int *gpu = malloc(SCATTER_RECORDS * sizeof(*gpu));
	unsigned long long *pairs = malloc(SCATTER_RECORDS * 2U * sizeof(*pairs));
	double payload = (double)SCATTER_RECORDS * SCATTER_RECORD * SCATTER_PASSES;
	unsigned int count = SCATTER_RECORDS;
	unsigned int best_warps = 0;
	double best = 0.0;
	CUmodule module;
	CUresult ret;
	unsigned int i;

	memset(&c, 0, sizeof(c));
	c.d2h = strcmp(op, "d2h") == 0;
	c.source = malloc(REGION_BYTES);
	c.expected = malloc(REGION_BYTES);
	c.readback = malloc(REGION_BYTES);
	if (!remote || !gpu || !pairs || !c.source || !c.expected || !c.readback)
		die("malloc scatter buffers failed");

	pick_slots(remote, SCATTER_RECORDS, SCATTER_SEED);
	pick_slots(gpu, SCATTER_RECORDS, SCATTER_SEED ^ 0x9e3779b97f4a7c15ULL);
	fill_scatter_source(c.source);
	memset(c.expected, SCATTER_POISON, REGION_BYTES);
	for (i = 0; i < SCATTER_RECORDS; i++) {
		size_t from = (size_t)(c.d2h ? gpu[i] : remote[i]) * SCATTER_SLOT;
		size_t to = (size_t)(c.d2h ? remote[i] : gpu[i]) * SCATTER_SLOT;

		pairs[2U * i] = from;
		pairs[2U * i + 1U] = to;
		memcpy(c.expected + to, c.source + from, SCATTER_RECORD);
	}

	ret = cuMemAlloc(&c.gpu, REGION_BYTES);
	if (ret)
		die_cu("alloc scatter gpu", ret);
	ret = cuMemAlloc(&c.pairs, SCATTER_RECORDS * 2U * sizeof(*pairs));
	if (ret)
		die_cu("alloc scatter pairs", ret);
	ret = cuMemAlloc(&c.flush, L2_FLUSH_BYTES);
	if (ret)
		die_cu("alloc l2 flush", ret);
	ret = cuMemcpyHtoD(c.pairs, pairs, SCATTER_RECORDS * 2U * sizeof(*pairs));
	if (ret)
		die_cu("copy pairs", ret);
	if (c.d2h) {
		ret = cuMemcpyHtoD(c.gpu, c.source, REGION_BYTES);
		if (ret)
			die_cu("copy scatter source", ret);
	} else {
		memcpy(g_host, c.source, REGION_BYTES);
		cache_invalidate(g_host, REGION_BYTES);
	}

	build_scatter_ptx(ptx, sizeof(ptx));
	module = load_ptx(ptx, PTX_OPT_DEFAULT);
	ret = cuModuleGetFunction(&c.fn, module, "scatter");
	if (ret)
		die_cu("scatter", ret);
	ret = cuEventCreate(&c.start, 0);
	if (ret)
		die_cu("event", ret);
	ret = cuEventCreate(&c.stop, 0);
	if (ret)
		die_cu("event", ret);
	if (c.d2h) {
		c.args[0] = &c.gpu;
		c.args[1] = &g_dev;
	} else {
		c.args[0] = &g_dev;
		c.args[1] = &c.gpu;
	}
	c.args[2] = &c.pairs;
	c.args[3] = &count;

	for (i = 0; i < sizeof(k_scatter_warps) / sizeof(k_scatter_warps[0]); i++) {
		unsigned int warps = k_scatter_warps[i];
		double mbps[REPS];
		double ns[REPS];
		unsigned int rep;
		unsigned int pass;
		size_t bad;
		double mid;

		(void)scatter_pass_ms(&c, warps);
		/* The measured passes alone must leave every record in place. */
		scatter_poison_dst(&c);
		for (rep = 0; rep < REPS; rep++) {
			double ms = 0.0;

			for (pass = 0; pass < SCATTER_PASSES; pass++)
				ms += scatter_pass_ms(&c, warps);
			mbps[rep] = payload / 1e3 / ms;
			ns[rep] = ms * 1e6 / ((double)SCATTER_RECORDS * SCATTER_PASSES);
		}
		bad = scatter_verify(&c);
		mid = median3(mbps[0], mbps[1], mbps[2]);
		printf("scatter op=%s record=%u slot=%u records=%u warps=%u MBps=%.2f ns_per_record=%.2f bad_bytes=%zu\n",
		       op, SCATTER_RECORD, SCATTER_SLOT, SCATTER_RECORDS, warps, mid,
		       median3(ns[0], ns[1], ns[2]), bad);
		fflush(stdout);
		if (bad)
			die("scatter copy left wrong bytes");
		if (mid > best) {
			best = mid;
			best_warps = warps;
		}
	}
	printf("scatter op=%s max_MBps=%.2f warps=%u\n", op, best, best_warps);

	cuEventDestroy(c.start);
	cuEventDestroy(c.stop);
	cuModuleUnload(module);
	cuMemFree(c.flush);
	cuMemFree(c.pairs);
	cuMemFree(c.gpu);
	free(c.readback);
	free(c.expected);
	free(c.source);
	free(pairs);
	free(gpu);
	free(remote);
}

static void run_scatter_all(void)
{
	unsigned int i;

	for (i = 0; i < sizeof(k_scatter_ops) / sizeof(k_scatter_ops[0]); i++)
		run_scatter(k_scatter_ops[i]);
}

/* One warp covers 512B in one instruction. Smaller grains still use one warp. */
static unsigned int page_grain_warps(unsigned int grain)
{
	if (grain <= 512U)
		return 1U;
	return (grain + 511U) / 512U;
}

static unsigned int page_line_bytes(unsigned int grain)
{
	return (grain + 127U) & ~127U;
}

/*
 * Emit the loads for one page grain.
 *
 * one_warp: a single warp issues every 512B piece, back to back.
 * otherwise: warp w reads bytes [w*512, min(grain, (w+1)*512)).
 * Pieces below 16B use one thread and a 4B or 8B load.
 */
static void emit_page_loads(char *dst, size_t cap, unsigned int grain, int one_warp,
			    int latency)
{
	unsigned int chunks = (grain + 511U) / 512U;
	unsigned int chunk;
	unsigned int reg = 0;
	char line[192];

	for (chunk = 0; chunk < chunks; chunk++) {
		unsigned int off = chunk * 512U;
		unsigned int left = grain - off;
		unsigned int piece = left > 512U ? 512U : left;
		unsigned int lanes = piece >= 16U ? piece / 16U : 1U;
		const char *pred = "";

		if (!one_warp && chunks > 1U) {
			snprintf(line, sizeof(line), " setp.eq.u32 %%q, %%r5, %u;\n", chunk);
			append_ptx(dst, cap, line);
			pred = "@%q ";
		}
		if (lanes < WARP_THREADS || piece < 16U) {
			snprintf(line, sizeof(line), " setp.lt.u32 %%p3, %%r7, %u;\n", lanes);
			append_ptx(dst, cap, line);
			if (pred[0])
				append_ptx(dst, cap, " and.pred %p3, %p3, %q;\n");
			pred = "@%p3 ";
		}
		if (piece == 4U) {
			snprintf(line, sizeof(line),
				 " %sld.global.u32 %%r6, [%%rd5];\n"
				 " %scvt.u64.u32 %%rd%u, %%r6;\n",
				 pred, pred, 16U + reg);
			append_ptx(dst, cap, line);
			reg++;
		} else if (piece == 8U) {
			snprintf(line, sizeof(line), " %sld.global.u64 %%rd%u, [%%rd5];\n",
				 pred, 16U + reg);
			append_ptx(dst, cap, line);
			reg++;
		} else {
			snprintf(line, sizeof(line),
				 " %sld.global.v2.u64 {%%rd%u, %%rd%u}, [%%rd8+%u];\n",
				 pred, 16U + reg, 17U + reg, off);
			append_ptx(dst, cap, line);
			reg += 2U;
			/* 264B is sixteen 16B loads plus one 8B load on the next lane. */
			if ((piece & 8U) != 0U) {
				snprintf(line, sizeof(line), " setp.eq.u32 %%p3, %%r7, %u;\n", lanes);
				append_ptx(dst, cap, line);
				if (!one_warp && chunks > 1U)
					append_ptx(dst, cap, " and.pred %p3, %p3, %q;\n");
				snprintf(line, sizeof(line),
					 " @%%p3 ld.global.u64 %%rd%u, [%%rd8+%u];\n",
					 16U + reg, off);
				append_ptx(dst, cap, line);
				reg++;
			}
		}
		(void)latency;
	}
	if (reg > 16U)
		die("page grain needs more load registers");
}

static void emit_page_use(char *dst, size_t cap, unsigned int grain, int one_warp, int latency)
{
	unsigned int chunks = (grain + 511U) / 512U;
	unsigned int chunk;
	unsigned int reg = 0;
	char line[192];

	for (chunk = 0; chunk < chunks; chunk++) {
		unsigned int off = chunk * 512U;
		unsigned int left = grain - off;
		unsigned int piece = left > 512U ? 512U : left;
		unsigned int lanes = piece >= 16U ? piece / 16U : 1U;
		const char *pred = "";

		if (!one_warp && chunks > 1U) {
			snprintf(line, sizeof(line), " setp.eq.u32 %%q, %%r5, %u;\n", chunk);
			append_ptx(dst, cap, line);
			pred = "@%q ";
		}
		if (lanes < WARP_THREADS || piece < 16U) {
			snprintf(line, sizeof(line), " setp.lt.u32 %%p3, %%r7, %u;\n", lanes);
			append_ptx(dst, cap, line);
			if (pred[0])
				append_ptx(dst, cap, " and.pred %p3, %p3, %q;\n");
			pred = "@%p3 ";
		}
		if (latency) {
			/* Shared stores wait for the loads; the barrier waits for the stores. */
			if (piece < 16U) {
				snprintf(line, sizeof(line),
					 " %sst.shared.u64 [page_buf], %%rd%u;\n",
					 pred, 16U + reg);
				append_ptx(dst, cap, line);
				reg++;
			} else {
				snprintf(line, sizeof(line),
					 " mul.wide.u32 %%rd7, %%r7, 16;\n"
					 " mov.u64 %%rd9, page_buf;\n"
					 " add.u64 %%rd9, %%rd9, %%rd7;\n"
					 " %sst.shared.v2.u64 [%%rd9+%u], {%%rd%u, %%rd%u};\n",
					 pred, off, 16U + reg, 17U + reg);
				append_ptx(dst, cap, line);
				reg += 2U;
				if ((piece & 8U) != 0U) {
					snprintf(line, sizeof(line), " setp.eq.u32 %%p3, %%r7, %u;\n",
						 lanes);
					append_ptx(dst, cap, line);
					if (!one_warp && chunks > 1U)
						append_ptx(dst, cap, " and.pred %p3, %p3, %q;\n");
					snprintf(line, sizeof(line),
						 " mul.wide.u32 %%rd7, %%r7, 16;\n"
						 " mov.u64 %%rd9, page_buf;\n"
						 " add.u64 %%rd9, %%rd9, %%rd7;\n"
						 " @%%p3 st.shared.u64 [%%rd9+%u], %%rd%u;\n",
						 off, 16U + reg);
					append_ptx(dst, cap, line);
					reg++;
				}
			}
		} else if (piece < 16U) {
			snprintf(line, sizeof(line), " %sadd.u64 %%rd4, %%rd4, %%rd%u;\n",
				 pred, 16U + reg);
			append_ptx(dst, cap, line);
			reg++;
		} else {
			snprintf(line, sizeof(line),
				 " %sadd.u64 %%rd4, %%rd4, %%rd%u;\n"
				 " %sadd.u64 %%rd4, %%rd4, %%rd%u;\n",
				 pred, 16U + reg, pred, 17U + reg);
			append_ptx(dst, cap, line);
			reg += 2U;
			if ((piece & 8U) != 0U) {
				snprintf(line, sizeof(line), " setp.eq.u32 %%p3, %%r7, %u;\n", lanes);
				append_ptx(dst, cap, line);
				if (!one_warp && chunks > 1U)
					append_ptx(dst, cap, " and.pred %p3, %p3, %q;\n");
				snprintf(line, sizeof(line), " @%%p3 add.u64 %%rd4, %%rd4, %%rd%u;\n",
					 16U + reg);
				append_ptx(dst, cap, line);
				reg++;
			}
		}
	}
}

/* Same lanes and addresses as the read kernel, but each access is a store. */
static void emit_page_stores(char *dst, size_t cap, unsigned int grain, int one_warp)
{
	unsigned int chunks = (grain + 511U) / 512U;
	unsigned int chunk;
	char line[192];

	/* Values depend on the wrap count, so a rewrite stores different bytes. */
	append_ptx(dst, cap,
		   " cvt.u64.u32 %rd14, %r11;\n"
		   " xor.b64 %rd14, %rd14, 0x1122334455667788;\n"
		   " xor.b64 %rd15, %rd14, 0x8877665544332211;\n");
	for (chunk = 0; chunk < chunks; chunk++) {
		unsigned int off = chunk * 512U;
		unsigned int left = grain - off;
		unsigned int piece = left > 512U ? 512U : left;
		unsigned int lanes = piece >= 16U ? piece / 16U : 1U;
		const char *pred = "";

		if (!one_warp && chunks > 1U) {
			snprintf(line, sizeof(line), " setp.eq.u32 %%q, %%r5, %u;\n", chunk);
			append_ptx(dst, cap, line);
			pred = "@%q ";
		}
		if (lanes < WARP_THREADS || piece < 16U) {
			snprintf(line, sizeof(line), " setp.lt.u32 %%p3, %%r7, %u;\n", lanes);
			append_ptx(dst, cap, line);
			if (pred[0])
				append_ptx(dst, cap, " and.pred %p3, %p3, %q;\n");
			pred = "@%p3 ";
		}
		if (piece < 16U)
			die("page write grain is below 16B");
		snprintf(line, sizeof(line),
			 " %sst.global.wt.v2.u64 [%%rd8+%u], {%%rd14, %%rd15};\n",
			 pred, off);
		append_ptx(dst, cap, line);
		if ((piece & 8U) != 0U) {
			snprintf(line, sizeof(line), " setp.eq.u32 %%p3, %%r7, %u;\n", lanes);
			append_ptx(dst, cap, line);
			if (!one_warp && chunks > 1U)
				append_ptx(dst, cap, " and.pred %p3, %p3, %q;\n");
			snprintf(line, sizeof(line),
				 " @%%p3 st.global.wt.u64 [%%rd8+%u], %%rd14;\n", off);
			append_ptx(dst, cap, line);
		}
	}
}

static void build_page_bw_ptx(char *ptx, size_t ptx_size, unsigned int grain, int one_warp,
			      int write)
{
	char loads[ACCESS_CAP];
	char uses[ACCESS_CAP];
	unsigned int warps = one_warp ? 1U : page_grain_warps(grain);
	int n;

	loads[0] = '\0';
	uses[0] = '\0';
	if (write) {
		emit_page_stores(loads, sizeof(loads), grain, one_warp);
	} else {
		emit_page_loads(loads, sizeof(loads), grain, one_warp, 0);
		emit_page_use(uses, sizeof(uses), grain, one_warp, 0);
	}
	n = snprintf(ptx, ptx_size,
		     ".version 8.3\n.target sm_80\n.address_size 64\n"
		     ".visible .entry %s(.param .u64 base, .param .u32 pages,"
		     " .param .u32 groups, .param .u32 rounds, .param .u64 sink)\n{\n",
		     write ? "page_wr" : "page_bw");
	finish_snprintf(n, ptx_size);
	{
		size_t used = strlen(ptx);

		n = snprintf(ptx + used, ptx_size - used,
		     " .reg .u64 %%rd<40>;\n .reg .u32 %%r<13>;\n"
		     " .reg .pred %%p;\n .reg .pred %%q;\n .reg .pred %%p3;\n"
		     " ld.param.u64 %%rd1, [base];\n"
		     " ld.param.u32 %%r1, [pages];\n"
		     " ld.param.u32 %%r2, [groups];\n"
		     " ld.param.u32 %%r9, [rounds];\n"
		     " ld.param.u64 %%rd3, [sink];\n"
		     " mov.u32 %%r3, %%ctaid.x;\n"
		     " mov.u32 %%r4, %%tid.x;\n"
		     " mov.u32 %%r8, %%ntid.x;\n"
		     " mad.lo.u32 %%r0, %%r3, %%r8, %%r4;\n"
		     " shr.u32 %%r5, %%r4, 5;\n"
		     " and.b32 %%r7, %%r4, 31;\n"
		     " shr.u32 %%r10, %%r0, %u;\n"
		     " mul.wide.u32 %%rd6, %%r7, 16;\n"
		     " mov.u64 %%rd4, 0;\n"
		     " mov.u32 %%r12, 0;\n"
		     " mov.u32 %%r6, %%r10;\n"
		     " mov.u32 %%r11, 0;\n"
		     "loop:\n"
		     " setp.ge.u32 %%p, %%r12, %%r9;\n"
		     " @%%p bra done;\n"
		     "wrap:\n"
		     " setp.lt.u32 %%p, %%r6, %%r1;\n"
		     " @%%p bra wrapped;\n"
		     " sub.u32 %%r6, %%r6, %%r1;\n"
		     " add.u32 %%r11, %%r11, 1;\n"
		     " bra wrap;\n"
		     "wrapped:\n"
		     " mul.wide.u32 %%rd5, %%r6, 4096;\n"
		     " add.u64 %%rd5, %%rd1, %%rd5;\n"
		     " add.u64 %%rd8, %%rd5, %%rd6;\n"
		     "%s"
		     "%s"
		     "%s"
		     " add.u32 %%r6, %%r6, %%r2;\n"
		     " add.u32 %%r12, %%r12, 1;\n"
		     " bra loop;\n"
		     "done:\n"
		     "%s"
		     " ret;\n}\n",
		     warps == 1U ? 5U : (warps == 2U ? 6U : warps == 4U ? 7U : 8U),
		     loads, uses,
		     write ? " setp.ne.u32 %p, %r7, 0;\n"
			     " @%p bra norec;\n"
			     " setp.eq.u32 %p, %r6, 0;\n"
			     " @%p st.global.wt.u32 [%rd3+16], %r11;\n"
			     " shr.u32 %r8, %r1, 1;\n"
			     " setp.eq.u32 %p, %r6, %r8;\n"
			     " @%p st.global.wt.u32 [%rd3+20], %r11;\n"
			     " sub.u32 %r8, %r1, 1;\n"
			     " setp.eq.u32 %p, %r6, %r8;\n"
			     " @%p st.global.wt.u32 [%rd3+24], %r11;\n"
			     "norec:\n"
			   : "",
		     write ? " membar.sys;\n mov.u32 %r8, 1;\n st.global.wt.u32 [%rd3], %r8;\n"
			   : " setp.eq.u64 %p, %rd4, 0x5af3107a4000beef;\n @%p st.global.u64 [%rd3], %rd4;\n");
		finish_snprintf(n, ptx_size - used);
	}
}

static void build_page_lat_ptx(char *ptx, size_t ptx_size, unsigned int grain, int one_warp)
{
	char loads[ACCESS_CAP];
	char uses[ACCESS_CAP];
	unsigned int warps = one_warp ? 1U : page_grain_warps(grain);
	int n;

	loads[0] = '\0';
	uses[0] = '\0';
	emit_page_loads(loads, sizeof(loads), grain, one_warp, 1);
	emit_page_use(uses, sizeof(uses), grain, one_warp, 1);
	n = snprintf(ptx, ptx_size,
		     ".version 8.3\n.target sm_80\n.address_size 64\n"
		     ".visible .entry page_lat(.param .u64 base, .param .u32 steps,"
		     " .param .u64 cycles, .param .u64 sink)\n{\n"
		     " .reg .u64 %%rd<40>;\n .reg .u32 %%r<9>;\n"
		     " .reg .pred %%p;\n .reg .pred %%q;\n .reg .pred %%p3;\n"
		     " .shared .align 8 .u64 page_buf[512];\n"
		     " .shared .align 4 .u32 next_idx;\n"
		     " ld.param.u64 %%rd1, [base];\n"
		     " ld.param.u32 %%r2, [steps];\n"
		     " ld.param.u64 %%rd2, [cycles];\n"
		     " ld.param.u64 %%rd3, [sink];\n"
		     " mov.u32 %%r4, %%tid.x;\n"
		     " shr.u32 %%r5, %%r4, 5;\n"
		     " and.b32 %%r7, %%r4, 31;\n"
		     " mul.wide.u32 %%rd6, %%r7, 16;\n"
		     " mul.wide.u32 %%rd7, %%r4, 8;\n"
		     " add.u64 %%rd3, %%rd3, %%rd7;\n"
		     " mov.u32 %%r3, 0;\n"
		     " mov.u64 %%rd0, 0;\n"
		     " mov.u64 %%rd4, 0;\n"
		     " mov.u64 %%rd10, %%clock64;\n"
		     "loop:\n"
		     " mul.wide.u32 %%rd5, %%r3, 4096;\n"
		     " add.u64 %%rd5, %%rd1, %%rd5;\n"
		     " add.u64 %%rd8, %%rd5, %%rd6;\n"
		     "%s"
		     "%s"
		     " bar.sync 0;\n"
		     " setp.eq.u32 %%p, %%r4, 0;\n"
		     " @%%p ld.shared.u64 %%rd0, [page_buf];\n"
		     " @%%p cvt.u32.u64 %%r3, %%rd0;\n"
		     " @%%p st.shared.u32 [next_idx], %%r3;\n"
		     " bar.sync 0;\n"
		     " ld.shared.u32 %%r3, [next_idx];\n"
		     " add.u64 %%rd4, %%rd4, %%rd0;\n"
		     " sub.u32 %%r2, %%r2, 1;\n"
		     " setp.ne.u32 %%p, %%r2, 0;\n"
		     " @%%p bra loop;\n"
		     " mov.u64 %%rd11, %%clock64;\n"
		     " sub.u64 %%rd11, %%rd11, %%rd10;\n"
		     " setp.eq.u32 %%p, %%r4, 0;\n"
		     " @%%p st.global.u64 [%%rd2], %%rd11;\n"
		     " st.global.u64 [%%rd3], %%rd4;\n"
		     " ret;\n}\n",
		     loads, uses);
	finish_snprintf(n, ptx_size);
	(void)warps;
}

static void fill_page_chase(void *buf, size_t bytes, int random)
{
	unsigned int pages = (unsigned int)(bytes / PAGE_BYTES);
	unsigned int *order = malloc(pages * sizeof(*order));
	unsigned long long state = CHASE_SEED;
	unsigned int i;
	unsigned char *base = buf;

	if (!order)
		die("malloc page order failed");
	for (i = 0; i < pages; i++)
		order[i] = i;
	if (random) {
		for (i = pages - 1; i > 0; i--) {
			unsigned int j = (unsigned int)(rng_next(&state) % (i + 1U));
			unsigned int tmp = order[i];

			order[i] = order[j];
			order[j] = tmp;
		}
	}
	memset(buf, 0, bytes);
	for (i = 0; i < pages; i++) {
		unsigned int cur = order[i];
		unsigned int next = order[(i + 1U) % pages];

		*(unsigned long long *)(base + (size_t)cur * PAGE_BYTES) = next;
	}
	free(order);
	cache_invalidate(buf, bytes);
}

static unsigned long long run_page_lat_kernel(const char *ptx, unsigned int steps,
					     unsigned int threads)
{
	CUmodule module = load_ptx(ptx, PTX_OPT_IN_ORDER);
	CUfunction fn;
	CUdeviceptr cycles_dev = 0;
	CUdeviceptr sink_dev = 0;
	CUresult ret;
	unsigned long long cycles = 0;
	void *args[4];

	ret = cuModuleGetFunction(&fn, module, "page_lat");
	if (ret)
		die_cu("page_lat", ret);
	ret = cuMemAlloc(&cycles_dev, sizeof(cycles));
	if (ret)
		die_cu("alloc cycles", ret);
	ret = cuMemAlloc(&sink_dev, threads * sizeof(unsigned long long));
	if (ret)
		die_cu("alloc sink", ret);
	args[0] = &g_dev;
	args[1] = &steps;
	args[2] = &cycles_dev;
	args[3] = &sink_dev;
	launch(fn, 1, threads, args);
	ret = cuCtxSynchronize();
	if (ret)
		die_cu("sync", ret);
	ret = cuMemcpyDtoH(&cycles, cycles_dev, sizeof(cycles));
	if (ret)
		die_cu("copy cycles", ret);
	cuMemFree(sink_dev);
	cuMemFree(cycles_dev);
	cuModuleUnload(module);
	return cycles;
}

static void run_page_lat(unsigned int grain, const char *method, size_t bytes, int random)
{
	char ptx[PTX_CAP];
	unsigned int pages = (unsigned int)(bytes / PAGE_BYTES);
	unsigned int warps = strcmp(method, "w1") == 0 ? 1U : page_grain_warps(grain);
	unsigned int threads = warps * WARP_THREADS;
	unsigned int rep;
	double ns[REPS];

	fill_page_chase(g_host, bytes, random);
	build_page_lat_ptx(ptx, sizeof(ptx), grain, strcmp(method, "w1") == 0);
	(void)run_page_lat_kernel(ptx, pages, threads);
	for (rep = 0; rep < REPS; rep++)
		ns[rep] = cycles_to_ns(run_page_lat_kernel(ptx, pages, threads), pages);
	printf("page_lat grain=%u method=%s order=%s ns=%.2f steps=%u warps=%u\n",
	       grain, method, random ? "random" : "seq",
	       median3(ns[0], ns[1], ns[2]), pages, warps);
}

static double time_page_bw(CUfunction fn, unsigned int blocks, unsigned int threads,
			   void **args, CUevent start, CUevent stop)
{
	unsigned int pass;
	float ms = 0.f;
	CUresult ret;

	ret = cuEventRecord(start, NULL);
	if (ret)
		die_cu("record", ret);
	(void)pass;
	launch(fn, blocks, threads, args);
	ret = cuEventRecord(stop, NULL);
	if (ret)
		die_cu("record", ret);
	ret = cuEventSynchronize(stop);
	if (ret)
		die_cu("event sync", ret);
	ret = cuEventElapsedTime(&ms, start, stop);
	if (ret)
		die_cu("elapsed", ret);
	if (ms <= 0.f)
		die("page bandwidth timer returned zero");
	return (double)ms;
}

static unsigned int page_observed_generation(const unsigned char *page)
{
	unsigned long long first = 0;
	unsigned int i;

	for (i = 0; i < 8U; i++)
		first |= (unsigned long long)page[i] << (8U * i);
	return (unsigned int)(first ^ 0x1122334455667788ULL);
}

static unsigned int page_last_generation(unsigned int page, unsigned int pages,
					 unsigned int groups, unsigned int rounds)
{
	unsigned long long total = (unsigned long long)rounds * groups;
	unsigned long long last;

	if (page >= total)
		die("page was never written");
	last = page + ((total - 1ULL - page) / pages) * pages;
	return (unsigned int)(last / pages);
}

static void check_page_writes(unsigned int grain, size_t bytes, unsigned int groups,
			      unsigned int rounds)
{
	const unsigned char *base = g_host;
	unsigned int pages = (unsigned int)(bytes / PAGE_BYTES);
	unsigned int sample[] = { 0U, pages / 2U, pages - 1U };
	unsigned int s;
	unsigned int i;

	cache_invalidate(g_host, bytes);
	for (s = 0; s < 3U; s++) {
		const unsigned char *sample_page = base + (size_t)sample[s] * PAGE_BYTES;

		fprintf(stderr, "sample page %u observed_generation %u expected_generation %u\n",
			sample[s], page_observed_generation(sample_page),
			page_last_generation(sample[s], pages, groups, rounds));
	}
	for (s = 0; s < 3U; s++) {
		unsigned char *page = (unsigned char *)base + (size_t)sample[s] * PAGE_BYTES;
		unsigned int generation = page_last_generation(sample[s], pages, groups, rounds);
		unsigned long long first = 0x1122334455667788ULL ^ generation;
		unsigned long long second = first ^ 0x8877665544332211ULL;

		/* Drop a line that may have been cached before the last rewrite landed. */
		cache_invalidate(page, PAGE_BYTES);
		for (i = 0; i < grain; i++) {
			unsigned int word = i / 8U;
			unsigned int byte = i % 8U;
			unsigned long long value = (word & 1U) ? second : first;
			unsigned char expect = (unsigned char)(value >> (8U * byte));

			if (page[i] != expect) {
				unsigned char snap[16];
				CUresult copy_ret;

				fprintf(stderr,
					"page %u byte %u generation %u expect %02x got %02x observed_generation %u\n",
					sample[s], i, generation, expect, page[i],
					page_observed_generation(page));
				copy_ret = cuMemcpyDtoH(snap,
							g_dev + (CUdeviceptr)sample[s] * PAGE_BYTES,
							sizeof(snap));
				if (copy_ret)
					fprintf(stderr, "device readback failed\n");
				else
					fprintf(stderr,
						"device page %u byte0 %02x observed_generation %u\n",
						sample[s], snap[0],
						page_observed_generation(snap));
				unsigned int bad = 0;
				unsigned int shown = 0;
				unsigned int p;

				for (p = 0; p < pages; p++) {
					const unsigned char *one = base + (size_t)p * PAGE_BYTES;
					unsigned int expect_gen = page_last_generation(p, pages, groups, rounds);
					unsigned int got_gen = page_observed_generation(one);

					if (got_gen == expect_gen)
						continue;
					bad++;
					if (shown < 8U) {
						fprintf(stderr,
							"mismatch page %u expected_generation %u observed_generation %u\n",
							p, expect_gen, got_gen);
						shown++;
					}
				}
				fprintf(stderr, "mismatch pages %u of %u\n", bad, pages);
				die("page write did not land in host memory");
			}
		}
		if (grain < PAGE_BYTES && page[grain] != 0) {
			fprintf(stderr, "page %u byte %u past grain got %02x\n",
				sample[s], grain, page[grain]);
			die("page write ran past the grain");
		}
	}
}

static void run_page_bw(unsigned int grain, const char *method, size_t bytes, int write)
{
	char ptx[PTX_CAP];
	int one_warp = 0;
	unsigned int page_warps = page_grain_warps(grain);
	unsigned int pages = (unsigned int)(bytes / PAGE_BYTES);
	unsigned int groups = PAGE_BW_WARPS / page_warps;
	unsigned int threads = page_warps * WARP_THREADS;
	unsigned int blocks = groups;
	unsigned int rounds = PAGE_BW_ROUNDS;
	unsigned int rep;
	double mbps[REPS];
	double line[REPS];
	CUmodule module;
	CUfunction fn;
	CUdeviceptr sink_dev = 0;
	void *flag_host = NULL;
	CUevent start;
	CUevent stop;
	CUresult ret;
	void *args[5];
	double payload = (double)rounds * groups * grain;
	double lines = (double)rounds * groups * page_line_bytes(grain);

	/* One page group per block keeps the warps of a page together. */
	if (threads > 1024U)
		die("page warp group exceeds one block");
	memset(g_host, 0, bytes);
	cache_invalidate(g_host, bytes);
	build_page_bw_ptx(ptx, sizeof(ptx), grain, one_warp, write);
	module = load_ptx(ptx, PTX_OPT_DEFAULT);
	ret = cuModuleGetFunction(&fn, module, write ? "page_wr" : "page_bw");
	if (ret)
		die_cu(write ? "page_wr" : "page_bw", ret);
	if (write) {
		flag_host = mmap(NULL, PAGE_BYTES, PROT_READ | PROT_WRITE,
				 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		if (flag_host == MAP_FAILED)
			die("mmap write flag failed");
		ret = cuMemHostRegister(flag_host, PAGE_BYTES,
					CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP);
		if (ret)
			die_cu("register write flag", ret);
		ret = cuMemHostGetDevicePointer(&sink_dev, flag_host, 0);
		if (ret)
			die_cu("write flag pointer", ret);
	} else {
		ret = cuMemAlloc(&sink_dev, sizeof(unsigned long long));
		if (ret)
			die_cu("alloc sink", ret);
	}
	ret = cuEventCreate(&start, 0);
	if (ret)
		die_cu("event", ret);
	ret = cuEventCreate(&stop, 0);
	if (ret)
		die_cu("event", ret);
	args[0] = &g_dev;
	args[1] = &pages;
	args[2] = &groups;
	args[3] = &rounds;
	args[4] = &sink_dev;

	if (write) {
		memset(flag_host, 0, PAGE_BYTES);
		cache_invalidate(flag_host, PAGE_BYTES);
	}
	(void)time_page_bw(fn, blocks, threads, args, start, stop);
	for (rep = 0; rep < REPS; rep++) {
		double ms;

		if (write) {
			memset(flag_host, 0, PAGE_BYTES);
			cache_invalidate(flag_host, PAGE_BYTES);
		}
		ms = time_page_bw(fn, blocks, threads, args, start, stop);

		mbps[rep] = payload / 1e3 / ms;
		line[rep] = lines / 1e3 / ms;
	}
	if (write) {
		unsigned int spins = 0;

		fflush(stdout);
		ret = cuCtxSynchronize();
		if (ret)
			die_cu("write sync", ret);
		for (;;) {
			cache_invalidate(flag_host, PAGE_BYTES);
			if (*(volatile unsigned int *)flag_host == 1U)
				break;
			if (++spins > 100000000U)
				die("write completion flag did not reach host memory");
		}
		cache_invalidate(flag_host, PAGE_BYTES);
		fprintf(stderr,
			"gpu recorded generations page0=%u mid=%u last=%u\n",
			((volatile unsigned int *)flag_host)[4],
			((volatile unsigned int *)flag_host)[5],
			((volatile unsigned int *)flag_host)[6]);
		check_page_writes(grain, bytes, groups, rounds);
	}
	printf("page_bw grain=%u op=%s method=%s warps=%u page_warps=%u rounds=%u pages=%u MBps=%.2f line_MBps=%.2f\n",
	       grain, write ? "wr" : "rd", method, PAGE_BW_WARPS, page_warps, rounds, pages,
	       median3(mbps[0], mbps[1], mbps[2]),
	       median3(line[0], line[1], line[2]));

	cuEventDestroy(start);
	cuEventDestroy(stop);
	if (write) {
		cuMemHostUnregister(flag_host);
		munmap(flag_host, PAGE_BYTES);
	} else {
		cuMemFree(sink_dev);
	}
	cuModuleUnload(module);
}

static void run_page(size_t bytes)
{
	unsigned int i;

	printf("page region_bytes=%zu pages=%u warps=%u\n",
	       bytes, (unsigned int)(bytes / PAGE_BYTES), PAGE_BW_WARPS);
	for (i = 0; i < sizeof(k_page_grains) / sizeof(k_page_grains[0]); i++) {
		unsigned int grain = k_page_grains[i];

		run_page_lat(grain, "w1", bytes, 1);
		run_page_lat(grain, "w1", bytes, 0);
		run_page_bw(grain, "wave", bytes, 0);
		run_page_bw(grain, "wave", bytes, 1);
		if (page_grain_warps(grain) > 1U) {
			run_page_lat(grain, "w2", bytes, 1);
			run_page_lat(grain, "w2", bytes, 0);
		}
	}
}

static void run_all(void)
{
	unsigned int i;

	if (run_check() != 0)
		die("correctness check failed");
	for (i = 0; i < sizeof(k_grains) / sizeof(k_grains[0]); i++) {
		run_lat_rd(k_grains[i], 1);
		run_lat_rd(k_grains[i], 0);
		run_lat_wr(k_grains[i], 1);
		run_lat_wr(k_grains[i], 0);
		run_traverse(k_grains[i]);
	}
	run_bw_all();
	run_scatter_all();
}

static void dump_ptx(unsigned int grain)
{
	char ptx[PTX_CAP];
	unsigned int i;

	if (!grain_supported(grain))
		die("unsupported grain");
	build_check_ptx(ptx, sizeof(ptx), 0);
	fputs(ptx, stdout);
	build_check_ptx(ptx, sizeof(ptx), 1);
	fputs(ptx, stdout);
	build_lat_rd_ptx(ptx, sizeof(ptx), grain);
	fputs(ptx, stdout);
	build_lat_wr_ptx(ptx, sizeof(ptx), grain);
	fputs(ptx, stdout);
	build_traverse_ptx(ptx, sizeof(ptx), grain);
	fputs(ptx, stdout);
	for (i = 0; i < sizeof(k_bw_ops) / sizeof(k_bw_ops[0]); i++) {
		build_bw_ptx(ptx, sizeof(ptx), k_bw_ops[i]);
		fputs(ptx, stdout);
	}
	build_scatter_ptx(ptx, sizeof(ptx));
	fputs(ptx, stdout);
	build_page_bw_ptx(ptx, sizeof(ptx), 4096, 1, 0);
	fputs(ptx, stdout);
	build_page_bw_ptx(ptx, sizeof(ptx), 4096, 0, 0);
	fputs(ptx, stdout);
	build_page_bw_ptx(ptx, sizeof(ptx), 264, 1, 1);
	fputs(ptx, stdout);
	build_page_bw_ptx(ptx, sizeof(ptx), 4096, 0, 1);
	fputs(ptx, stdout);
	build_page_lat_ptx(ptx, sizeof(ptx), 4096, 0);
	fputs(ptx, stdout);
}

static void usage(const char *argv0)
{
	fprintf(stderr,
		"usage:\n"
		"  %s check <numa-id|local>\n"
		"  %s lat_rd <numa-id|local> <grain> [random|seq]\n"
		"  %s lat_wr <numa-id|local> <grain> [random|seq]\n"
		"  %s traverse <numa-id|local> <grain>\n"
		"  %s bw <numa-id|local>\n"
		"  %s scatter <numa-id|local> [h2d|d2h]\n"
		"  %s page <numa-id|local>\n"
		"  %s all <numa-id|local>\n"
		"  %s dump <grain>\n"
		"grains: 4 8 16 32 64 128 256 512 1024 264 656\n"
		"every timed access is a GPU load or store of cacheable memory\n",
		argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0);
}

int main(int argc, char **argv)
{
	const char *cmd;
	const char *target;
	int local;
	int numa_id = -1;
	void *buf;
	unsigned int grain = 0;
	int random = 1;
	int rc = 0;

	if (argc >= 2 && strcmp(argv[1], "dump") == 0) {
		if (argc < 3) {
			usage(argv[0]);
			return 1;
		}
		dump_ptx((unsigned int)atoi(argv[2]));
		return 0;
	}
	if (argc < 3) {
		usage(argv[0]);
		return 1;
	}
	cmd = argv[1];
	target = argv[2];
	local = strcmp(target, "local") == 0;
	if (!local)
		numa_id = atoi(target);

	if (strcmp(cmd, "page") == 0) {
		size_t bytes = page_region_bytes();

		buf = map_region(numa_id, local, bytes);
		cuda_begin(buf, bytes);
		run_page(bytes);
		cuda_end();
		munlock(buf, bytes);
		munmap(buf, bytes);
		return 0;
	}

	buf = map_region(numa_id, local, REGION_BYTES);
	cuda_begin(buf, REGION_BYTES);

	if (strcmp(cmd, "check") == 0) {
		rc = run_check();
	} else if (strcmp(cmd, "all") == 0) {
		run_all();
	} else if (strcmp(cmd, "lat_rd") == 0 || strcmp(cmd, "lat_wr") == 0) {
		if (argc < 4) {
			usage(argv[0]);
			rc = 1;
		} else {
			grain = (unsigned int)atoi(argv[3]);
			if (argc > 4 && strcmp(argv[4], "seq") == 0)
				random = 0;
			if (!grain_supported(grain))
				die("unsupported grain");
			if (strcmp(cmd, "lat_rd") == 0)
				run_lat_rd(grain, random);
			else
				run_lat_wr(grain, random);
		}
	} else if (strcmp(cmd, "traverse") == 0) {
		if (argc < 4) {
			usage(argv[0]);
			rc = 1;
		} else {
			grain = (unsigned int)atoi(argv[3]);
			if (!grain_supported(grain))
				die("unsupported grain");
			run_traverse(grain);
		}
	} else if (strcmp(cmd, "bw") == 0) {
		if (argc != 3) {
			usage(argv[0]);
			rc = 1;
		} else {
			run_bw_all();
		}
	} else if (strcmp(cmd, "page") == 0) {
		usage(argv[0]);
		rc = 1;
	} else if (strcmp(cmd, "scatter") == 0) {
		if (argc == 3)
			run_scatter_all();
		else if (strcmp(argv[3], "h2d") == 0 || strcmp(argv[3], "d2h") == 0)
			run_scatter(argv[3]);
		else {
			usage(argv[0]);
			rc = 1;
		}
	} else {
		usage(argv[0]);
		rc = 1;
	}

	cuda_end();
	munlock(buf, REGION_BYTES);
	munmap(buf, REGION_BYTES);

	if (rc == 0 && strcmp(cmd, "all") == 0) {
		size_t bytes = page_region_bytes();

		buf = map_region(numa_id, local, bytes);
		cuda_begin(buf, bytes);
		run_page(bytes);
		cuda_end();
		munlock(buf, bytes);
		munmap(buf, bytes);
	}
	return rc;
}
