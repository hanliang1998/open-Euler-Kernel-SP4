/*
 * Single-instruction ld/st latency from node2 to host memory borrowed from node1.
 *
 * One AArch64 or A100 instruction can move 4, 8, or 16 bytes. 32B through 1KB,
 * 264B, and 656B cannot be issued as one ld/st instruction, so this program
 * refuses those sizes.
 *
 * Build on node2:
 *   gcc -O2 -o obmm_ubmem_ldst obmm_ubmem_ldst.c -ldl
 *
 * Run on node2, after the remote NUMA borrow exists:
 *   ./obmm_ubmem_ldst cpu <numa-id>
 *   ./obmm_ubmem_ldst gpu <numa-id>
 *   ./obmm_ubmem_ldst cpu local
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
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
#define STRIDE 128U
#define STORE_ITERS 100000U
#define CHASE_SEED 0x9e3779b97f4a7c15ULL

typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;

struct sample {
	double raw_ns;
	double adj_ns;
	unsigned long long sink;
};

static const unsigned int k_sizes[] = { 4, 8, 16 };
static const unsigned int k_rejected[] = { 32, 64, 128, 256, 512, 1024, 264, 656 };

static void die(const char *msg)
{
	fprintf(stderr, "%s\n", msg);
	exit(1);
}

static void *map_region(int numa_id, int local)
{
	void *buf;
	unsigned long mask;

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
	if (mlock(buf, REGION_BYTES) != 0) {
		perror("mlock");
		exit(1);
	}
	return buf;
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

static unsigned int slot_count(void)
{
	return (unsigned int)(REGION_BYTES / STRIDE);
}

static unsigned long long rng_next(unsigned long long *state)
{
	*state = *state * 6364136223846793005ULL + 1ULL;
	return *state;
}

/* Build one cycle through every slot so each timed load misses a new line. */
static void fill_chase(void *buf, unsigned int width)
{
	unsigned int n = slot_count();
	unsigned int *order;
	unsigned int i;
	unsigned long long state = CHASE_SEED;
	unsigned char *base = buf;

	order = malloc(n * sizeof(*order));
	if (!order)
		die("malloc chase order failed");
	for (i = 0; i < n; i++)
		order[i] = i;
	for (i = n - 1; i > 0; i--) {
		unsigned int j = (unsigned int)(rng_next(&state) % (i + 1));
		unsigned int tmp = order[i];

		order[i] = order[j];
		order[j] = tmp;
	}

	memset(buf, 0, REGION_BYTES);
	for (i = 0; i < n; i++) {
		unsigned int cur = order[i];
		unsigned int next = order[(i + 1) % n];
		unsigned char *slot = base + (size_t)cur * STRIDE;

		if (width == 4)
			*(unsigned int *)slot = next;
		else
			*(unsigned long long *)slot = next;
		if (width == 16)
			*(unsigned long long *)(slot + 8) = 0x100000000ULL + next;
	}
	free(order);
	cache_invalidate(buf, REGION_BYTES);
}

static void fill_store_targets(void *buf)
{
	memset(buf, 0, REGION_BYTES);
	cache_invalidate(buf, REGION_BYTES);
}

static unsigned long long expected_store(unsigned int width, unsigned int i)
{
	return 0x53544f5245000000ULL ^ ((unsigned long long)width << 32) ^ i;
}

static int verify_chase(void *buf, unsigned int width, unsigned long long sink,
			unsigned int steps)
{
	unsigned int n = slot_count();
	unsigned int idx = 0;
	unsigned int i;
	unsigned long long expect = 0;
	unsigned char *base = buf;

	for (i = 0; i < steps; i++) {
		unsigned char *slot = base + (size_t)idx * STRIDE;
		unsigned int next;

		if (width == 4)
			next = *(unsigned int *)slot;
		else
			next = (unsigned int)*(unsigned long long *)slot;
		if (next >= n) {
			fprintf(stderr, "chase index %u is outside %u slots\n", next, n);
			return -1;
		}
		expect += next;
		if (width == 16)
			expect += *(unsigned long long *)(slot + 8);
		idx = next;
	}
	if (expect != sink) {
		fprintf(stderr, "chase sink mismatch: got %llu expect %llu\n",
			sink, expect);
		return -1;
	}
	return 0;
}

static int verify_stores(void *buf, unsigned int width, unsigned int steps)
{
	unsigned int i;
	unsigned char *base = buf;

	cache_invalidate(buf, REGION_BYTES);
	for (i = 0; i < steps; i++) {
		unsigned char *slot = base + (size_t)i * STRIDE;
		unsigned long long got;

		if (width == 4)
			got = *(unsigned int *)slot;
		else
			got = *(unsigned long long *)slot;
		if (width == 4)
			got = (unsigned int)got;
		if ((width == 4 && got != (unsigned int)expected_store(width, i)) ||
		    (width != 4 && got != expected_store(width, i))) {
			fprintf(stderr, "store mismatch at %u: got 0x%llx\n", i, got);
			return -1;
		}
		if (width == 16 &&
		    *(unsigned long long *)(slot + 8) != ~expected_store(width, i)) {
			fprintf(stderr, "store high half mismatch at %u\n", i);
			return -1;
		}
	}
	return 0;
}

#if defined(__aarch64__)
static unsigned long long read_cntvct(void)
{
	unsigned long long value;

	__asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(value));
	return value;
}

static unsigned long long read_cntfrq(void)
{
	unsigned long long value;

	__asm__ volatile("mrs %0, cntfrq_el0" : "=r"(value));
	return value;
}

static double cycles_to_ns(unsigned long long cycles)
{
	return (double)cycles * 1e9 / (double)read_cntfrq();
}

static unsigned long long cpu_chase(void *buf, unsigned int width, unsigned int steps,
				    unsigned long long *cycles)
{
	unsigned char *base = buf;
	unsigned int idx = 0;
	unsigned int i;
	unsigned long long sink = 0;
	unsigned long long start;
	unsigned long long end;

	start = read_cntvct();
	for (i = 0; i < steps; i++) {
		unsigned char *slot = base + (size_t)idx * STRIDE;
		unsigned long long lo;
		unsigned long long hi;

		if (width == 4) {
			unsigned int next;

			__asm__ volatile("ldr %w0, [%1]" : "=r"(next) : "r"(slot) : "memory");
			idx = next;
		} else if (width == 8) {
			__asm__ volatile("ldr %0, [%1]" : "=r"(lo) : "r"(slot) : "memory");
			idx = (unsigned int)lo;
		} else {
			__asm__ volatile("ldp %0, %1, [%2]"
					 : "=r"(lo), "=r"(hi) : "r"(slot) : "memory");
			idx = (unsigned int)lo;
			sink += hi;
		}
		sink += idx;
	}
	end = read_cntvct();
	*cycles = end - start;
	return sink;
}

static void cpu_stores(void *buf, unsigned int width, unsigned int steps,
		       unsigned long long *cycles)
{
	unsigned char *base = buf;
	unsigned int i;
	unsigned long long start;
	unsigned long long end;

	start = read_cntvct();
	for (i = 0; i < steps; i++) {
		unsigned char *slot = base + (size_t)i * STRIDE;
		unsigned long long value = expected_store(width, i);
		unsigned long long high = ~value;

		if (width == 4) {
			unsigned int narrow = (unsigned int)value;

			__asm__ volatile("str %w0, [%1]" :: "r"(narrow), "r"(slot) : "memory");
		} else if (width == 8) {
			__asm__ volatile("str %0, [%1]" :: "r"(value), "r"(slot) : "memory");
		} else {
			__asm__ volatile("stp %0, %1, [%2]"
					 :: "r"(value), "r"(high), "r"(slot) : "memory");
		}
		__asm__ volatile("dsb sy" ::: "memory");
	}
	end = read_cntvct();
	*cycles = end - start;
}

static unsigned long long cpu_overhead(unsigned int steps, unsigned long long *cycles)
{
	unsigned int i;
	unsigned long long sink = 0;
	unsigned long long start;
	unsigned long long end;

	start = read_cntvct();
	for (i = 0; i < steps; i++) {
		sink += i;
		__asm__ volatile("" : "+r"(sink));
	}
	end = read_cntvct();
	*cycles = end - start;
	return sink;
}

static int measure_cpu(void *buf, const char *where)
{
	unsigned int s;
	unsigned int loads = slot_count();

	printf("cpu %s: one ld/st instruction, dependent chain, cache cleaned first\n", where);
	printf("%-6s %-8s %12s %12s %12s\n", "op", "bytes", "raw_ns", "adj_ns", "iters");

	for (s = 0; s < sizeof(k_sizes) / sizeof(k_sizes[0]); s++) {
		unsigned int width = k_sizes[s];
		unsigned long long load_cycles = 0;
		unsigned long long store_cycles = 0;
		unsigned long long over_cycles = 0;
		unsigned long long sink;
		double load_raw;
		double store_raw;
		double over_raw;

		fill_chase(buf, width);
		sink = cpu_chase(buf, width, loads, &load_cycles);
		if (verify_chase(buf, width, sink, loads) != 0)
			return 1;
		cpu_overhead(loads, &over_cycles);
		load_raw = cycles_to_ns(load_cycles) / loads;
		over_raw = cycles_to_ns(over_cycles) / loads;
		printf("%-6s %-8u %12.2f %12.2f %12u\n", "ld", width, load_raw,
		       load_raw - over_raw, loads);

		fill_store_targets(buf);
		cpu_stores(buf, width, STORE_ITERS, &store_cycles);
		if (verify_stores(buf, width, STORE_ITERS) != 0)
			return 1;
		store_raw = cycles_to_ns(store_cycles) / STORE_ITERS;
		printf("%-6s %-8u %12.2f %12.2f %12u\n", "st", width, store_raw,
		       store_raw, STORE_ITERS);
	}
	return 0;
}
#else
static int measure_cpu(void *buf, const char *where)
{
	(void)buf;
	(void)where;
	fprintf(stderr, "CPU ld/st timing requires AArch64 on node2\n");
	return 1;
}
#endif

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
static CUresult (*cuModuleLoadData)(CUmodule *, const void *);
static CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
static CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
				  unsigned int, unsigned int, unsigned int,
				  unsigned int, void *, void **, void **);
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
		fprintf(stderr, "missing symbol %s in libcuda.so.1\n", name);
		exit(1);
	}
	return sym;
}

static void load_cuda(void)
{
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
	cuModuleLoadData = load_sym("cuModuleLoadData");
	cuModuleGetFunction = load_sym("cuModuleGetFunction");
	cuLaunchKernel = load_sym("cuLaunchKernel");
	cuGetErrorName = load_sym("cuGetErrorName");
}

/*
 * Each loop iteration issues exactly one ld or one st.
 * ld.global.cv bypasses L1 so the access goes toward host memory.
 */
static const char ptx_src[] =
	".version 7.0\n"
	".target sm_80\n"
	".address_size 64\n"
	".visible .entry chase_ld_4(.param .u64 base, .param .u32 steps,"
	" .param .u64 cycles, .param .u64 sink)\n"
	"{\n"
	" .reg .u64 %rd<10>;\n"
	" .reg .u32 %r<6>;\n"
	" .reg .pred %p;\n"
	" ld.param.u64 %rd1, [base];\n"
	" ld.param.u32 %r1, [steps];\n"
	" ld.param.u64 %rd2, [cycles];\n"
	" ld.param.u64 %rd3, [sink];\n"
	" mov.u32 %r2, 0;\n"
	" mov.u64 %rd4, 0;\n"
	" mov.u64 %rd5, %clock64;\n"
	"ld4_loop:\n"
	" mul.wide.u32 %rd6, %r2, 128;\n"
	" add.u64 %rd7, %rd1, %rd6;\n"
	" ld.global.cv.u32 %r2, [%rd7];\n"
	" cvt.u64.u32 %rd8, %r2;\n"
	" add.u64 %rd4, %rd4, %rd8;\n"
	" sub.u32 %r1, %r1, 1;\n"
	" setp.ne.u32 %p, %r1, 0;\n"
	" @%p bra ld4_loop;\n"
	" mov.u64 %rd9, %clock64;\n"
	" sub.u64 %rd9, %rd9, %rd5;\n"
	" st.global.u64 [%rd2], %rd9;\n"
	" st.global.u64 [%rd3], %rd4;\n"
	" ret;\n"
	"}\n"
	".visible .entry chase_ld_8(.param .u64 base, .param .u32 steps,"
	" .param .u64 cycles, .param .u64 sink)\n"
	"{\n"
	" .reg .u64 %rd<10>;\n"
	" .reg .u32 %r<4>;\n"
	" .reg .pred %p;\n"
	" ld.param.u64 %rd1, [base];\n"
	" ld.param.u32 %r1, [steps];\n"
	" ld.param.u64 %rd2, [cycles];\n"
	" ld.param.u64 %rd3, [sink];\n"
	" mov.u64 %rd4, 0;\n"
	" mov.u64 %rd5, 0;\n"
	" mov.u64 %rd6, %clock64;\n"
	"ld8_loop:\n"
	" mul.lo.u64 %rd7, %rd4, 128;\n"
	" add.u64 %rd8, %rd1, %rd7;\n"
	" ld.global.cv.u64 %rd4, [%rd8];\n"
	" add.u64 %rd5, %rd5, %rd4;\n"
	" sub.u32 %r1, %r1, 1;\n"
	" setp.ne.u32 %p, %r1, 0;\n"
	" @%p bra ld8_loop;\n"
	" mov.u64 %rd9, %clock64;\n"
	" sub.u64 %rd9, %rd9, %rd6;\n"
	" st.global.u64 [%rd2], %rd9;\n"
	" st.global.u64 [%rd3], %rd5;\n"
	" ret;\n"
	"}\n"
	".visible .entry chase_ld_16(.param .u64 base, .param .u32 steps,"
	" .param .u64 cycles, .param .u64 sink)\n"
	"{\n"
	" .reg .u64 %rd<12>;\n"
	" .reg .u32 %r<4>;\n"
	" .reg .pred %p;\n"
	" ld.param.u64 %rd1, [base];\n"
	" ld.param.u32 %r1, [steps];\n"
	" ld.param.u64 %rd2, [cycles];\n"
	" ld.param.u64 %rd3, [sink];\n"
	" mov.u64 %rd4, 0;\n"
	" mov.u64 %rd5, 0;\n"
	" mov.u64 %rd6, %clock64;\n"
	"ld16_loop:\n"
	" mul.lo.u64 %rd7, %rd4, 128;\n"
	" add.u64 %rd8, %rd1, %rd7;\n"
	" ld.global.cv.v2.u64 {%rd4, %rd10}, [%rd8];\n"
	" add.u64 %rd5, %rd5, %rd4;\n"
	" add.u64 %rd5, %rd5, %rd10;\n"
	" sub.u32 %r1, %r1, 1;\n"
	" setp.ne.u32 %p, %r1, 0;\n"
	" @%p bra ld16_loop;\n"
	" mov.u64 %rd9, %clock64;\n"
	" sub.u64 %rd9, %rd9, %rd6;\n"
	" st.global.u64 [%rd2], %rd9;\n"
	" st.global.u64 [%rd3], %rd5;\n"
	" ret;\n"
	"}\n"
	".visible .entry store_4(.param .u64 base, .param .u32 steps, .param .u64 cycles)\n"
	"{\n"
	" .reg .u64 %rd<8>;\n"
	" .reg .u32 %r<5>;\n"
	" .reg .pred %p;\n"
	" ld.param.u64 %rd1, [base];\n"
	" ld.param.u32 %r1, [steps];\n"
	" ld.param.u64 %rd2, [cycles];\n"
	" mov.u32 %r2, 0;\n"
	" mov.u64 %rd3, %clock64;\n"
	"st4_loop:\n"
	" mul.wide.u32 %rd4, %r2, 128;\n"
	" add.u64 %rd5, %rd1, %rd4;\n"
	" xor.b32 %r3, %r2, 0x45000000;\n"
	" st.global.u32 [%rd5], %r3;\n"
	" membar.gl;\n"
	" add.u32 %r2, %r2, 1;\n"
	" sub.u32 %r1, %r1, 1;\n"
	" setp.ne.u32 %p, %r1, 0;\n"
	" @%p bra st4_loop;\n"
	" mov.u64 %rd6, %clock64;\n"
	" sub.u64 %rd6, %rd6, %rd3;\n"
	" st.global.u64 [%rd2], %rd6;\n"
	" ret;\n"
	"}\n"
	".visible .entry store_8(.param .u64 base, .param .u32 steps, .param .u64 cycles)\n"
	"{\n"
	" .reg .u64 %rd<9>;\n"
	" .reg .u32 %r<4>;\n"
	" .reg .pred %p;\n"
	" ld.param.u64 %rd1, [base];\n"
	" ld.param.u32 %r1, [steps];\n"
	" ld.param.u64 %rd2, [cycles];\n"
	" mov.u32 %r2, 0;\n"
	" mov.u64 %rd3, %clock64;\n"
	"st8_loop:\n"
	" mul.wide.u32 %rd4, %r2, 128;\n"
	" add.u64 %rd5, %rd1, %rd4;\n"
	" cvt.u64.u32 %rd6, %r2;\n"
	" mov.u64 %rd7, 0x53544f5245000000;\n"
	" xor.b64 %rd6, %rd6, %rd7;\n"
	" xor.b64 %rd6, %rd6, 0x800000000;\n"
	" st.global.u64 [%rd5], %rd6;\n"
	" membar.gl;\n"
	" add.u32 %r2, %r2, 1;\n"
	" sub.u32 %r1, %r1, 1;\n"
	" setp.ne.u32 %p, %r1, 0;\n"
	" @%p bra st8_loop;\n"
	" mov.u64 %rd8, %clock64;\n"
	" sub.u64 %rd8, %rd8, %rd3;\n"
	" st.global.u64 [%rd2], %rd8;\n"
	" ret;\n"
	"}\n"
	".visible .entry store_16(.param .u64 base, .param .u32 steps, .param .u64 cycles)\n"
	"{\n"
	" .reg .u64 %rd<10>;\n"
	" .reg .u32 %r<4>;\n"
	" .reg .pred %p;\n"
	" ld.param.u64 %rd1, [base];\n"
	" ld.param.u32 %r1, [steps];\n"
	" ld.param.u64 %rd2, [cycles];\n"
	" mov.u32 %r2, 0;\n"
	" mov.u64 %rd3, %clock64;\n"
	"st16_loop:\n"
	" mul.wide.u32 %rd4, %r2, 128;\n"
	" add.u64 %rd5, %rd1, %rd4;\n"
	" cvt.u64.u32 %rd6, %r2;\n"
	" mov.u64 %rd7, 0x53544f5245000000;\n"
	" xor.b64 %rd6, %rd6, %rd7;\n"
	" mov.u64 %rd8, 0x1000000000;\n"
	" xor.b64 %rd6, %rd6, %rd8;\n"
	" not.b64 %rd9, %rd6;\n"
	" st.global.v2.u64 [%rd5], {%rd6, %rd9};\n"
	" membar.gl;\n"
	" add.u32 %r2, %r2, 1;\n"
	" sub.u32 %r1, %r1, 1;\n"
	" setp.ne.u32 %p, %r1, 0;\n"
	" @%p bra st16_loop;\n"
	" mov.u64 %rd8, %clock64;\n"
	" sub.u64 %rd8, %rd8, %rd3;\n"
	" st.global.u64 [%rd2], %rd8;\n"
	" ret;\n"
	"}\n"
	".visible .entry loop_overhead(.param .u32 steps, .param .u64 cycles)\n"
	"{\n"
	" .reg .u64 %rd<5>;\n"
	" .reg .u32 %r<3>;\n"
	" .reg .pred %p;\n"
	" ld.param.u32 %r1, [steps];\n"
	" ld.param.u64 %rd1, [cycles];\n"
	" mov.u64 %rd2, 0;\n"
	" mov.u64 %rd3, %clock64;\n"
	"ov_loop:\n"
	" add.u64 %rd2, %rd2, 1;\n"
	" sub.u32 %r1, %r1, 1;\n"
	" setp.ne.u32 %p, %r1, 0;\n"
	" @%p bra ov_loop;\n"
	" mov.u64 %rd0, %clock64;\n"
	" sub.u64 %rd0, %rd0, %rd3;\n"
	" st.global.u64 [%rd1], %rd0;\n"
	" ret;\n"
	"}\n";

static void launch_checked(CUfunction fn, void **args)
{
	CUresult ret = cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, NULL, args, NULL);

	if (ret)
		die_cu("cuLaunchKernel", ret);
	ret = cuCtxSynchronize();
	if (ret)
		die_cu("cuCtxSynchronize", ret);
}

static int measure_gpu(void *buf, const char *where)
{
	CUdevice device;
	CUcontext ctx;
	CUmodule module;
	CUdeviceptr dev = 0;
	CUdeviceptr cycles_dev = 0;
	CUdeviceptr sink_dev = 0;
	CUresult ret;
	int clock_khz = 0;
	unsigned int s;
	unsigned int loads = slot_count();

	load_cuda();
	ret = cuInit(0);
	if (ret)
		die_cu("cuInit", ret);
	ret = cuDeviceGet(&device, 0);
	if (ret)
		die_cu("cuDeviceGet", ret);
	ret = cuDeviceGetAttribute(&clock_khz, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, device);
	if (ret)
		die_cu("cuDeviceGetAttribute", ret);
	ret = cuDevicePrimaryCtxRetain(&ctx, device);
	if (ret)
		die_cu("cuDevicePrimaryCtxRetain", ret);
	ret = cuCtxSetCurrent(ctx);
	if (ret)
		die_cu("cuCtxSetCurrent", ret);
	ret = cuMemHostRegister(buf, REGION_BYTES,
				CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP);
	if (ret)
		die_cu("cuMemHostRegister", ret);
	ret = cuMemHostGetDevicePointer(&dev, buf, 0);
	if (ret)
		die_cu("cuMemHostGetDevicePointer", ret);
	ret = cuMemAlloc(&cycles_dev, sizeof(unsigned long long));
	if (ret)
		die_cu("cuMemAlloc cycles", ret);
	ret = cuMemAlloc(&sink_dev, sizeof(unsigned long long));
	if (ret)
		die_cu("cuMemAlloc sink", ret);
	ret = cuModuleLoadData(&module, ptx_src);
	if (ret)
		die_cu("cuModuleLoadData", ret);

	printf("gpu %s: one ld/st instruction, clock %d kHz\n", where, clock_khz);
	printf("%-6s %-8s %12s %12s %12s\n", "op", "bytes", "raw_ns", "adj_ns", "iters");

	for (s = 0; s < sizeof(k_sizes) / sizeof(k_sizes[0]); s++) {
		unsigned int width = k_sizes[s];
		char name[32];
		CUfunction fn;
		unsigned long long cycles = 0;
		unsigned long long sink = 0;
		unsigned long long over = 0;
		unsigned int steps = loads;
		unsigned int store_steps = STORE_ITERS;
		void *ld_args[4];
		void *st_args[4];
		void *ov_args[2];
		double raw;
		double adj;

		fill_chase(buf, width);
		snprintf(name, sizeof(name), "chase_ld_%u", width);
		ret = cuModuleGetFunction(&fn, module, name);
		if (ret)
			die_cu(name, ret);
		ld_args[0] = &dev;
		ld_args[1] = &steps;
		ld_args[2] = &cycles_dev;
		ld_args[3] = &sink_dev;
		launch_checked(fn, ld_args);
		ret = cuMemcpyDtoH(&cycles, cycles_dev, sizeof(cycles));
		if (ret)
			die_cu("copy load cycles", ret);
		ret = cuMemcpyDtoH(&sink, sink_dev, sizeof(sink));
		if (ret)
			die_cu("copy load sink", ret);
		if (verify_chase(buf, width, sink, loads) != 0)
			return 1;

		ret = cuModuleGetFunction(&fn, module, "loop_overhead");
		if (ret)
			die_cu("loop_overhead", ret);
		ov_args[0] = &steps;
		ov_args[1] = &cycles_dev;
		launch_checked(fn, ov_args);
		ret = cuMemcpyDtoH(&over, cycles_dev, sizeof(over));
		if (ret)
			die_cu("copy overhead", ret);

		raw = (double)cycles * 1e6 / (double)clock_khz / loads;
		adj = raw - (double)over * 1e6 / (double)clock_khz / loads;
		printf("%-6s %-8u %12.2f %12.2f %12u\n", "ld", width, raw, adj, loads);

		fill_store_targets(buf);
		snprintf(name, sizeof(name), "store_%u", width);
		ret = cuModuleGetFunction(&fn, module, name);
		if (ret)
			die_cu(name, ret);
		st_args[0] = &dev;
		st_args[1] = &store_steps;
		st_args[2] = &cycles_dev;
		launch_checked(fn, st_args);
		ret = cuMemcpyDtoH(&cycles, cycles_dev, sizeof(cycles));
		if (ret)
			die_cu("copy store cycles", ret);
		if (verify_stores(buf, width, STORE_ITERS) != 0)
			return 1;
		raw = (double)cycles * 1e6 / (double)clock_khz / STORE_ITERS;
		printf("%-6s %-8u %12.2f %12.2f %12u\n", "st", width, raw, raw, STORE_ITERS);
	}

	cuMemFree(sink_dev);
	cuMemFree(cycles_dev);
	cuMemHostUnregister(buf);
	return 0;
}

static void print_rejected(void)
{
	unsigned int i;

	printf("sizes that cannot be one ld/st instruction on this CPU/A100 path:\n");
	for (i = 0; i < sizeof(k_rejected) / sizeof(k_rejected[0]); i++)
		printf("  skip %uB: one instruction cannot move this width\n", k_rejected[i]);
}

int main(int argc, char **argv)
{
	const char *mode;
	const char *target;
	int local;
	int numa_id = -1;
	void *buf;
	int rc;

	if (argc != 3) {
		fprintf(stderr, "usage: %s cpu|gpu <numa-id|local>\n", argv[0]);
		return 1;
	}
	mode = argv[1];
	target = argv[2];
	local = strcmp(target, "local") == 0;
	if (!local)
		numa_id = atoi(target);

	print_rejected();
	buf = map_region(numa_id, local);
	if (strcmp(mode, "cpu") == 0)
		rc = measure_cpu(buf, local ? "local" : "remote-numa");
	else if (strcmp(mode, "gpu") == 0)
		rc = measure_gpu(buf, local ? "local" : "remote-numa");
	else {
		fprintf(stderr, "mode must be cpu or gpu\n");
		rc = 1;
	}

	munlock(buf, REGION_BYTES);
	munmap(buf, REGION_BYTES);
	return rc;
}
