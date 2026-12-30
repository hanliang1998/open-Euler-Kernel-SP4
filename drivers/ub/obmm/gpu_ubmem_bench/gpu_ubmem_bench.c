/*
 * GPU benchmarks for cacheable remote host DRAM.
 *
 * The cases follow ublmbench, but every timed access is a GPU ld/st on the
 * importer, against memory borrowed as a cacheable NUMA node:
 *   check     GPU read and GPU write correctness
 *   lat_rd    pointer-chase read latency, random and sequential
 *   lat_wr    write latency = (chase + store + membar) - (chase + membar)
 *   traverse  sequential read of the whole region
 *   bw        rd wr rdwr frd fwr frdwr
 *
 * An A100 ld/st moves at most 16 bytes. A larger grain is several 16B
 * accesses, plus an 8B or 4B remainder, the same way ublmbench splits a
 * grain above one CPU instruction into several instructions.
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
#define CU_DEVICE_ATTRIBUTE_CLOCK_RATE 13

#define REGION_BYTES (64UL * 1024UL * 1024UL)
#define CHASE_SEED 0x1234abcdULL
#define BW_BLOCKS 128
#define BW_THREADS 256
#define LAT_STORE_ITERS 100000U
#define REPS 3
#define PTX_CAP 16384
#define ACCESS_CAP 8192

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
static const char *k_bw_ops[] = { "rd", "wr", "rdwr", "frd", "fwr", "frdwr" };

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

static unsigned int gpu_ops(unsigned int grain)
{
	unsigned int ops = grain / 16U;

	grain %= 16U;
	if (grain >= 8U) {
		ops++;
		grain -= 8U;
	}
	if (grain >= 4U)
		ops++;
	return ops;
}

/* Pointer-chase slots stay at least one 64B line apart, and fit the grain. */
static unsigned int lat_stride(unsigned int grain)
{
	unsigned int stride = grain < 64U ? 64U : grain;

	return align_up(stride, access_align(grain));
}

/* Sparse bandwidth uses a 4x stride, matching ublmbench rd/wr. */
static unsigned int bw_stride(unsigned int grain, int full)
{
	unsigned int stride = full ? grain : grain * 4U;

	if (stride < grain)
		stride = grain;
	return align_up(stride, access_align(grain));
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

static int bw_op_supported(const char *op)
{
	unsigned int i;

	for (i = 0; i < sizeof(k_bw_ops) / sizeof(k_bw_ops[0]); i++) {
		if (strcmp(k_bw_ops[i], op) == 0)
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

static void *map_region(int numa_id, int local)
{
	void *buf;
	unsigned long mask;
	int node;

	buf = mmap(NULL, REGION_BYTES, PROT_READ | PROT_WRITE,
		   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (buf == MAP_FAILED) {
		perror("mmap");
		exit(1);
	}
	if (!local) {
		if (numa_id < 0 || numa_id >= (int)(8 * sizeof(mask)))
			die("numa id out of range");
		mask = 1UL << numa_id;
		if (syscall(SYS_mbind, buf, REGION_BYTES, MPOL_BIND, &mask,
			    8 * sizeof(mask), MPOL_MF_MOVE | MPOL_MF_STRICT) != 0) {
			perror("mbind");
			exit(1);
		}
	}
	memset(buf, 0, REGION_BYTES);
	if (!local) {
		node = page_numa_node(buf);
		printf("first page numa node=%d requested=%d\n", node, numa_id);
		if (node != numa_id)
			die("pages are not on the borrowed NUMA node");
	}
	if (mlock(buf, REGION_BYTES) != 0)
		perror("mlock warning");
	return buf;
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
static CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, size_t);
static CUresult (*cuModuleLoadData)(CUmodule *, const void *);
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

static void cuda_begin(void *host)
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
	cuMemsetD8 = load_sym("cuMemsetD8_v2");
	cuModuleLoadData = load_sym("cuModuleLoadData");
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
	ret = cuMemHostRegister(host, REGION_BYTES,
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

static CUmodule load_ptx(const char *ptx)
{
	CUmodule module;
	CUresult ret;

	maybe_dump_ptx(ptx);
	ret = cuModuleLoadData(&module, ptx);
	if (ret)
		die_cu("cuModuleLoadData", ret);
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
 * One logical access of grain bytes at addr_reg.
 * Loads leave the first 8 bytes, or the 4-byte value zero-extended, in %rd6.
 * Every loaded word is added into %rd4 so later pieces cannot be dropped.
 * Stores use %rd8/%rd9 for 8B and 16B pieces and %r8 for a 4B piece.
 */
static void emit_loaded_piece(char *dst, size_t dst_size, int first, int wide)
{
	if (first) {
		append_ptx(dst, dst_size, " mov.u64 %rd0, %rd6;\n");
		if (wide)
			append_ptx(dst, dst_size, " add.u64 %rd4, %rd4, %rd7;\n");
	} else {
		append_ptx(dst, dst_size, " add.u64 %rd4, %rd4, %rd6;\n");
		if (wide)
			append_ptx(dst, dst_size, " add.u64 %rd4, %rd4, %rd7;\n");
	}
}

static void emit_access(char *dst, size_t dst_size, unsigned int grain, int write,
			const char *addr_reg, int volat)
{
	unsigned int off = 0;
	int first = 1;
	char line[192];
	const char *ld = volat ? "ld.volatile.global" : "ld.global.ca";
	const char *st = volat ? "st.volatile.global" : "st.global";

	while (off + 16U <= grain) {
		if (write) {
			snprintf(line, sizeof(line),
				 " %s.v2.u64 [%s+%u], {%%rd8, %%rd9};\n",
				 st, addr_reg, off);
			append_ptx(dst, dst_size, line);
		} else {
			snprintf(line, sizeof(line),
				 " %s.v2.u64 {%%rd6, %%rd7}, [%s+%u];\n",
				 ld, addr_reg, off);
			append_ptx(dst, dst_size, line);
			emit_loaded_piece(dst, dst_size, first, 1);
			first = 0;
		}
		off += 16U;
	}
	if (off + 8U <= grain) {
		if (write) {
			snprintf(line, sizeof(line), " %s.u64 [%s+%u], %%rd8;\n",
				 st, addr_reg, off);
			append_ptx(dst, dst_size, line);
		} else {
			snprintf(line, sizeof(line), " %s.u64 %%rd6, [%s+%u];\n",
				 ld, addr_reg, off);
			append_ptx(dst, dst_size, line);
			emit_loaded_piece(dst, dst_size, first, 0);
			first = 0;
		}
		off += 8U;
	}
	if (off + 4U <= grain) {
		if (write) {
			snprintf(line, sizeof(line), " %s.u32 [%s+%u], %%r8;\n",
				 st, addr_reg, off);
			append_ptx(dst, dst_size, line);
		} else {
			snprintf(line, sizeof(line),
				 " %s.u32 %%r6, [%s+%u];\n"
				 " cvt.u64.u32 %%rd6, %%r6;\n",
				 ld, addr_reg, off);
			append_ptx(dst, dst_size, line);
			emit_loaded_piece(dst, dst_size, first, 0);
			first = 0;
		}
	}
	if (!write && !first)
		append_ptx(dst, dst_size, " mov.u64 %rd6, %rd0;\n");
}

static void finish_snprintf(int n, size_t cap)
{
	if (n < 0 || (size_t)n >= cap)
		die("PTX text was truncated");
}

static void build_lat_rd_ptx(char *ptx, size_t ptx_size, unsigned int grain)
{
	char access[ACCESS_CAP];
	int n;

	access[0] = '\0';
	emit_access(access, sizeof(access), grain, 0, "%rd5", 1);
	n = snprintf(ptx, ptx_size,
		     ".version 8.3\n.target sm_80\n.address_size 64\n"
		     ".visible .entry lat_rd(.param .u64 base, .param .u32 stride,"
		     " .param .u32 steps, .param .u64 cycles, .param .u64 sink)\n{\n"
		     " .reg .u64 %%rd<12>;\n .reg .u32 %%r<8>;\n .reg .pred %%p;\n"
		     " ld.param.u64 %%rd1, [base];\n"
		     " ld.param.u32 %%r1, [stride];\n"
		     " ld.param.u32 %%r2, [steps];\n"
		     " ld.param.u64 %%rd2, [cycles];\n"
		     " ld.param.u64 %%rd3, [sink];\n"
		     " mov.u32 %%r3, 0;\n"
		     " mov.u64 %%rd4, 0;\n"
		     " mov.u64 %%rd10, %%clock64;\n"
		     "loop:\n"
		     " mul.wide.u32 %%rd5, %%r3, %%r1;\n"
		     " add.u64 %%rd5, %%rd1, %%rd5;\n"
		     "%s"
		     "%s"
		     " add.u64 %%rd4, %%rd4, %%rd6;\n"
		     " sub.u32 %%r2, %%r2, 1;\n"
		     " setp.ne.u32 %%p, %%r2, 0;\n"
		     " @%%p bra loop;\n"
		     " mov.u64 %%rd11, %%clock64;\n"
		     " sub.u64 %%rd11, %%rd11, %%rd10;\n"
		     " st.global.u64 [%%rd2], %%rd11;\n"
		     " st.global.u64 [%%rd3], %%rd4;\n"
		     " ret;\n}\n",
		     access,
		     grain == 4U ? " mov.u32 %r3, %r6;\n" : " cvt.u32.u64 %r3, %rd6;\n");
	finish_snprintf(n, ptx_size);
}

static void build_lat_wr_ptx(char *ptx, size_t ptx_size, unsigned int grain, int with_store)
{
	char load_access[ACCESS_CAP];
	char store_access[ACCESS_CAP];
	unsigned int chase_grain = grain == 4U ? 8U : grain;
	int n;

	load_access[0] = '\0';
	store_access[0] = '\0';
	emit_access(load_access, sizeof(load_access), chase_grain, 0, "%rd5", 1);
	if (with_store)
		emit_access(store_access, sizeof(store_access), grain, 1, "%rd5", 1);
	n = snprintf(ptx, ptx_size,
		     ".version 8.3\n.target sm_80\n.address_size 64\n"
		     ".visible .entry lat_wr(.param .u64 base, .param .u32 stride,"
		     " .param .u32 steps, .param .u64 cycles, .param .u64 sink)\n{\n"
		     " .reg .u64 %%rd<12>;\n .reg .u32 %%r<9>;\n .reg .pred %%p;\n"
		     " ld.param.u64 %%rd1, [base];\n"
		     " ld.param.u32 %%r1, [stride];\n"
		     " ld.param.u32 %%r2, [steps];\n"
		     " ld.param.u64 %%rd2, [cycles];\n"
		     " ld.param.u64 %%rd3, [sink];\n"
		     " mov.u32 %%r3, 0;\n"
		     " mov.u64 %%rd4, 0;\n"
		     " mov.u64 %%rd8, 0x53544f5245000000;\n"
		     " mov.u64 %%rd9, 0x53544f5245000001;\n"
		     " mov.u32 %%r8, 0x53544f52;\n"
		     " mov.u64 %%rd10, %%clock64;\n"
		     "loop:\n"
		     " mul.wide.u32 %%rd5, %%r3, %%r1;\n"
		     " add.u64 %%rd5, %%rd1, %%rd5;\n"
		     "%s"
		     " cvt.u32.u64 %%r3, %%rd6;\n"
		     " add.u64 %%rd4, %%rd4, %%rd6;\n"
		     "%s"
		     " membar.sys;\n"
		     " sub.u32 %%r2, %%r2, 1;\n"
		     " setp.ne.u32 %%p, %%r2, 0;\n"
		     " @%%p bra loop;\n"
		     " mov.u64 %%rd11, %%clock64;\n"
		     " sub.u64 %%rd11, %%rd11, %%rd10;\n"
		     " st.global.u64 [%%rd2], %%rd11;\n"
		     " st.global.u64 [%%rd3], %%rd4;\n"
		     " ret;\n}\n",
		     load_access, store_access);
	finish_snprintf(n, ptx_size);
}

static void build_traverse_ptx(char *ptx, size_t ptx_size, unsigned int grain)
{
	char access[ACCESS_CAP];
	int n;

	access[0] = '\0';
	emit_access(access, sizeof(access), grain, 0, "%rd5", 1);
	n = snprintf(ptx, ptx_size,
		     ".version 8.3\n.target sm_80\n.address_size 64\n"
		     ".visible .entry traverse(.param .u64 base, .param .u32 stride,"
		     " .param .u32 steps, .param .u64 cycles, .param .u64 sink)\n{\n"
		     " .reg .u64 %%rd<12>;\n .reg .u32 %%r<8>;\n .reg .pred %%p;\n"
		     " ld.param.u64 %%rd1, [base];\n"
		     " ld.param.u32 %%r1, [stride];\n"
		     " ld.param.u32 %%r2, [steps];\n"
		     " ld.param.u64 %%rd2, [cycles];\n"
		     " ld.param.u64 %%rd3, [sink];\n"
		     " mov.u32 %%r3, 0;\n"
		     " mov.u64 %%rd4, 0;\n"
		     " mov.u64 %%rd10, %%clock64;\n"
		     "loop:\n"
		     " mul.wide.u32 %%rd5, %%r3, %%r1;\n"
		     " add.u64 %%rd5, %%rd1, %%rd5;\n"
		     "%s"
		     " add.u64 %%rd4, %%rd4, %%rd6;\n"
		     " add.u32 %%r3, %%r3, 1;\n"
		     " sub.u32 %%r2, %%r2, 1;\n"
		     " setp.ne.u32 %%p, %%r2, 0;\n"
		     " @%%p bra loop;\n"
		     " mov.u64 %%rd11, %%clock64;\n"
		     " sub.u64 %%rd11, %%rd11, %%rd10;\n"
		     " st.global.u64 [%%rd2], %%rd11;\n"
		     " st.global.u64 [%%rd3], %%rd4;\n"
		     " ret;\n}\n",
		     access);
	finish_snprintf(n, ptx_size);
}

static void build_bw_ptx(char *ptx, size_t ptx_size, unsigned int grain, const char *op)
{
	char load_access[ACCESS_CAP];
	char store_access[ACCESS_CAP];
	int do_load = strcmp(op, "wr") != 0 && strcmp(op, "fwr") != 0;
	int do_store = strcmp(op, "rd") != 0 && strcmp(op, "frd") != 0;
	int n;

	load_access[0] = '\0';
	store_access[0] = '\0';
	if (do_load)
		emit_access(load_access, sizeof(load_access), grain, 0, "%rd5", 0);
	if (do_store)
		emit_access(store_access, sizeof(store_access), grain, 1, "%rd5", 0);
	n = snprintf(ptx, ptx_size,
		     ".version 8.3\n.target sm_80\n.address_size 64\n"
		     ".visible .entry bw(.param .u64 base, .param .u32 stride,"
		     " .param .u32 steps, .param .u64 sink)\n{\n"
		     " .reg .u64 %%rd<12>;\n .reg .u32 %%r<12>;\n .reg .pred %%p;\n"
		     " .reg .pred %%p1;\n"
		     " ld.param.u64 %%rd1, [base];\n"
		     " ld.param.u32 %%r1, [stride];\n"
		     " ld.param.u32 %%r2, [steps];\n"
		     " ld.param.u64 %%rd3, [sink];\n"
		     " mov.u32 %%r4, %%ctaid.x;\n"
		     " mov.u32 %%r5, %%ntid.x;\n"
		     " mov.u32 %%r7, %%tid.x;\n"
		     " mad.lo.u32 %%r3, %%r4, %%r5, %%r7;\n"
		     " mov.u32 %%r10, %%r3;\n"
		     " mov.u32 %%r9, %%nctaid.x;\n"
		     " mul.lo.u32 %%r9, %%r9, %%r5;\n"
		     " mov.u64 %%rd4, 0;\n"
		     " mov.u64 %%rd8, 0x9e3779b97f4a7c15;\n"
		     " mov.u64 %%rd9, 0x517cc1b727220a95;\n"
		     " mov.u32 %%r8, 0x12345678;\n"
		     "loop:\n"
		     " setp.ge.u32 %%p, %%r3, %%r2;\n"
		     " @%%p bra done;\n"
		     " mul.wide.u32 %%rd5, %%r3, %%r1;\n"
		     " add.u64 %%rd5, %%rd1, %%rd5;\n"
		     "%s"
		     "%s"
		     "%s"
		     " add.u32 %%r3, %%r3, %%r9;\n"
		     " bra loop;\n"
		     "done:\n"
		     " setp.eq.u32 %%p1, %%r10, 0;\n"
		     " @%%p1 st.global.u64 [%%rd3], %%rd4;\n"
		     " ret;\n}\n",
		     load_access,
		     do_load ? " add.u64 %rd4, %rd4, %rd6;\n" : "",
		     store_access);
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
					   unsigned int stride, unsigned int steps,
					   unsigned long long *sink_out)
{
	CUmodule module = load_ptx(ptx);
	CUfunction fn;
	CUdeviceptr cycles_dev = 0;
	CUdeviceptr sink_dev = 0;
	CUresult ret;
	unsigned long long cycles = 0;
	unsigned long long sink = 0;
	void *args[5];

	ret = cuModuleGetFunction(&fn, module, entry);
	if (ret)
		die_cu(entry, ret);
	ret = cuMemAlloc(&cycles_dev, sizeof(cycles));
	if (ret)
		die_cu("alloc cycles", ret);
	ret = cuMemAlloc(&sink_dev, sizeof(sink));
	if (ret)
		die_cu("alloc sink", ret);
	args[0] = &g_dev;
	args[1] = &stride;
	args[2] = &steps;
	args[3] = &cycles_dev;
	args[4] = &sink_dev;
	launch(fn, 1, 1, args);
	ret = cuCtxSynchronize();
	if (ret)
		die_cu("sync", ret);
	ret = cuMemcpyDtoH(&cycles, cycles_dev, sizeof(cycles));
	if (ret)
		die_cu("copy cycles", ret);
	if (sink_out) {
		ret = cuMemcpyDtoH(&sink, sink_dev, sizeof(sink));
		if (ret)
			die_cu("copy sink", ret);
		*sink_out = sink;
	}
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
	module = load_ptx(ptx);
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
	module = load_ptx(ptx);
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
	unsigned int stride = lat_stride(grain);
	unsigned int steps = (unsigned int)(REGION_BYTES / stride);
	unsigned int rep;
	double ns[REPS];
	unsigned long long sink = 0;

	fill_chase(g_host, grain == 4U ? 4U : 8U, stride, random);
	build_lat_rd_ptx(ptx, sizeof(ptx), grain);
	(void)run_cycle_kernel(ptx, "lat_rd", stride, steps, &sink);
	for (rep = 0; rep < REPS; rep++) {
		unsigned long long cycles = run_cycle_kernel(ptx, "lat_rd", stride, steps, &sink);

		ns[rep] = cycles_to_ns(cycles, steps);
	}
	printf("lat_rd grain=%u gpu_ops=%u stride=%u order=%s ns=%.2f steps=%u\n",
	       grain, gpu_ops(grain), stride, random ? "random" : "seq",
	       median3(ns[0], ns[1], ns[2]), steps);
}

static unsigned long long run_lat_wr_once(const char *ptx, unsigned int stride, unsigned int steps)
{
	CUmodule module = load_ptx(ptx);
	CUfunction fn;
	CUdeviceptr cycles_dev = 0;
	CUdeviceptr sink_dev = 0;
	CUresult ret;
	void *args[5];
	unsigned long long cycles = 0;

	ret = cuModuleGetFunction(&fn, module, "lat_wr");
	if (ret)
		die_cu("lat_wr", ret);
	ret = cuMemAlloc(&cycles_dev, sizeof(cycles));
	if (ret)
		die_cu("alloc cycles", ret);
	ret = cuMemAlloc(&sink_dev, sizeof(cycles));
	if (ret)
		die_cu("alloc sink", ret);
	args[0] = &g_dev;
	args[1] = &stride;
	args[2] = &steps;
	args[3] = &cycles_dev;
	args[4] = &sink_dev;
	launch(fn, 1, 1, args);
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

static void run_lat_wr(unsigned int grain, int random)
{
	char ptx_store[PTX_CAP];
	char ptx_base[PTX_CAP];
	unsigned int stride = lat_stride(grain);
	unsigned int steps = LAT_STORE_ITERS;
	unsigned int slots = (unsigned int)(REGION_BYTES / stride);
	unsigned int index_bytes = 8U;
	unsigned int rep;
	double raw[REPS];
	double base[REPS];
	double diff[REPS];

	if (steps > slots)
		steps = slots;
	build_lat_wr_ptx(ptx_store, sizeof(ptx_store), grain, 1);
	build_lat_wr_ptx(ptx_base, sizeof(ptx_base), grain, 0);

	fill_chase(g_host, index_bytes, stride, random);
	(void)run_lat_wr_once(ptx_store, stride, steps);
	fill_chase(g_host, index_bytes, stride, random);
	(void)run_lat_wr_once(ptx_base, stride, steps);

	for (rep = 0; rep < REPS; rep++) {
		unsigned long long store_cycles;
		unsigned long long base_cycles;

		fill_chase(g_host, index_bytes, stride, random);
		store_cycles = run_lat_wr_once(ptx_store, stride, steps);
		fill_chase(g_host, index_bytes, stride, random);
		base_cycles = run_lat_wr_once(ptx_base, stride, steps);
		raw[rep] = cycles_to_ns(store_cycles, steps);
		base[rep] = cycles_to_ns(base_cycles, steps);
		diff[rep] = raw[rep] - base[rep];
	}
	printf("lat_wr grain=%u gpu_ops=%u stride=%u order=%s raw_ns=%.2f base_ns=%.2f ns=%.2f steps=%u\n",
	       grain, gpu_ops(grain), stride, random ? "random" : "seq",
	       median3(raw[0], raw[1], raw[2]),
	       median3(base[0], base[1], base[2]),
	       median3(diff[0], diff[1], diff[2]),
	       steps);
}

static void run_traverse(unsigned int grain)
{
	char ptx[PTX_CAP];
	unsigned int stride = traverse_stride(grain);
	unsigned int steps = (unsigned int)(REGION_BYTES / stride);
	unsigned int rep;
	double total_us[REPS];
	double ns[REPS];
	unsigned long long sink = 0;

	fill_pattern(g_host, 0x5452415645525345ULL);
	build_traverse_ptx(ptx, sizeof(ptx), grain);
	(void)run_cycle_kernel(ptx, "traverse", stride, steps, &sink);
	for (rep = 0; rep < REPS; rep++) {
		unsigned long long cycles = run_cycle_kernel(ptx, "traverse", stride, steps, &sink);

		total_us[rep] = (double)cycles * 1e3 / (double)g_clock_khz;
		ns[rep] = cycles_to_ns(cycles, steps);
	}
	printf("traverse grain=%u gpu_ops=%u stride=%u total_us=%.2f ns_per_access=%.2f steps=%u\n",
	       grain, gpu_ops(grain), stride,
	       median3(total_us[0], total_us[1], total_us[2]),
	       median3(ns[0], ns[1], ns[2]), steps);
}

static void run_bw(unsigned int grain, const char *op)
{
	char ptx[PTX_CAP];
	unsigned int stride;
	unsigned int steps;
	unsigned int rep;
	CUmodule module;
	CUfunction fn;
	CUdeviceptr sink_dev = 0;
	CUevent start;
	CUevent stop;
	CUresult ret;
	void *args[4];
	float ms = 0.f;
	double bytes;
	double mbps[REPS];
	int full = op[0] == 'f';

	stride = bw_stride(grain, full);
	steps = (unsigned int)(REGION_BYTES / stride);
	if (steps == 0U)
		die("bandwidth stride is larger than the region");
	fill_pattern(g_host, 0x42574d454d55424dULL);
	build_bw_ptx(ptx, sizeof(ptx), grain, op);
	module = load_ptx(ptx);
	ret = cuModuleGetFunction(&fn, module, "bw");
	if (ret)
		die_cu("bw", ret);
	ret = cuMemAlloc(&sink_dev, sizeof(unsigned long long));
	if (ret)
		die_cu("alloc sink", ret);
	args[0] = &g_dev;
	args[1] = &stride;
	args[2] = &steps;
	args[3] = &sink_dev;

	launch(fn, BW_BLOCKS, BW_THREADS, args);
	ret = cuCtxSynchronize();
	if (ret)
		die_cu("warmup", ret);

	ret = cuEventCreate(&start, 0);
	if (ret)
		die_cu("event", ret);
	ret = cuEventCreate(&stop, 0);
	if (ret)
		die_cu("event", ret);

	bytes = (double)steps * (double)grain;
	if (strcmp(op, "rdwr") == 0 || strcmp(op, "frdwr") == 0)
		bytes *= 2.0;

	for (rep = 0; rep < REPS; rep++) {
		ret = cuEventRecord(start, NULL);
		if (ret)
			die_cu("record", ret);
		launch(fn, BW_BLOCKS, BW_THREADS, args);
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
		mbps[rep] = (bytes / 1e6) / ((double)ms / 1e3);
	}
	printf("bw op=%s grain=%u gpu_ops=%u stride=%u MBps=%.2f\n",
	       op, grain, gpu_ops(grain), stride, median3(mbps[0], mbps[1], mbps[2]));

	cuEventDestroy(start);
	cuEventDestroy(stop);
	cuMemFree(sink_dev);
	cuModuleUnload(module);
}

static void run_all(void)
{
	unsigned int i;
	unsigned int j;

	if (run_check() != 0)
		die("correctness check failed");
	for (i = 0; i < sizeof(k_grains) / sizeof(k_grains[0]); i++) {
		run_lat_rd(k_grains[i], 1);
		run_lat_rd(k_grains[i], 0);
		run_lat_wr(k_grains[i], 1);
		run_traverse(k_grains[i]);
		for (j = 0; j < sizeof(k_bw_ops) / sizeof(k_bw_ops[0]); j++)
			run_bw(k_grains[i], k_bw_ops[j]);
	}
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
	build_lat_wr_ptx(ptx, sizeof(ptx), grain, 1);
	fputs(ptx, stdout);
	build_lat_wr_ptx(ptx, sizeof(ptx), grain, 0);
	fputs(ptx, stdout);
	build_traverse_ptx(ptx, sizeof(ptx), grain);
	fputs(ptx, stdout);
	for (i = 0; i < sizeof(k_bw_ops) / sizeof(k_bw_ops[0]); i++) {
		build_bw_ptx(ptx, sizeof(ptx), grain, k_bw_ops[i]);
		fputs(ptx, stdout);
	}
}

static void usage(const char *argv0)
{
	fprintf(stderr,
		"usage:\n"
		"  %s check <numa-id|local>\n"
		"  %s lat_rd <numa-id|local> <grain> [random|seq]\n"
		"  %s lat_wr <numa-id|local> <grain> [random|seq]\n"
		"  %s traverse <numa-id|local> <grain>\n"
		"  %s bw <numa-id|local> <rd|wr|rdwr|frd|fwr|frdwr> <grain>\n"
		"  %s all <numa-id|local>\n"
		"  %s dump <grain>\n"
		"grains: 4 8 16 32 64 128 256 512 1024 264 656\n"
		"every timed access is a GPU load or store of cacheable memory\n",
		argv0, argv0, argv0, argv0, argv0, argv0, argv0);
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

	buf = map_region(numa_id, local);
	cuda_begin(buf);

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
		if (argc < 5) {
			usage(argv[0]);
			rc = 1;
		} else {
			grain = (unsigned int)atoi(argv[4]);
			if (!grain_supported(grain) || !bw_op_supported(argv[3]))
				die("unsupported bandwidth op or grain");
			run_bw(grain, argv[3]);
		}
	} else {
		usage(argv[0]);
		rc = 1;
	}

	cuda_end();
	munlock(buf, REGION_BYTES);
	munmap(buf, REGION_BYTES);
	return rc;
}
