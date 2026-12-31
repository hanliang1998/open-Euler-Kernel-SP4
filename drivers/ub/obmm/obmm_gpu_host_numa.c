/*
 * Check that the local GPU can read and write CPU memory borrowed onto a
 * remote NUMA node. Create the borrow first, then pass the printed numa-id.
 *
 * Build:
 *   gcc -O2 -o obmm_gpu_host_numa obmm_gpu_host_numa.c -ldl
 *
 * Run on the importer, after:
 *   ubsectl create memory -t numa -s 128M -n cpu_for_gpu
 *
 *   ./obmm_gpu_host_numa 5
 *   ./obmm_gpu_host_numa 5 4M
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

#define READ_MAGIC 0x4350554d454d3031ULL
#define WRITE_MAGIC 0x4750555752495445ULL
#define MPOL_BIND 2
#define MPOL_MF_MOVE 2
#define MPOL_MF_STRICT 1
#define CU_MEMHOSTREGISTER_PORTABLE 0x01
#define CU_MEMHOSTREGISTER_DEVICEMAP 0x02

typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef void *CUcontext;

static void *cuda;
static CUresult (*cuInit)(unsigned int);
static CUresult (*cuDeviceGet)(CUdevice *, int);
static CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
static CUresult (*cuCtxSetCurrent)(CUcontext);
static CUresult (*cuCtxSynchronize)(void);
static CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
static CUresult (*cuMemFree)(CUdeviceptr);
static CUresult (*cuMemHostAlloc)(void **, size_t, unsigned int);
static CUresult (*cuMemFreeHost)(void *);
static CUresult (*cuMemHostRegister)(void *, size_t, unsigned int);
static CUresult (*cuMemHostUnregister)(void *);
static CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
static CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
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
	cuDevicePrimaryCtxRetain = load_sym("cuDevicePrimaryCtxRetain");
	cuCtxSetCurrent = load_sym("cuCtxSetCurrent");
	cuCtxSynchronize = load_sym("cuCtxSynchronize");
	cuMemAlloc = load_sym("cuMemAlloc_v2");
	cuMemFree = load_sym("cuMemFree_v2");
	cuMemHostAlloc = load_sym("cuMemHostAlloc");
	cuMemFreeHost = load_sym("cuMemFreeHost");
	cuMemHostRegister = load_sym("cuMemHostRegister_v2");
	cuMemHostUnregister = load_sym("cuMemHostUnregister");
	cuMemcpyHtoD = load_sym("cuMemcpyHtoD_v2");
	cuMemcpyDtoH = load_sym("cuMemcpyDtoH_v2");
	cuGetErrorName = load_sym("cuGetErrorName");
}

static size_t parse_size(const char *text)
{
	char *end = NULL;
	unsigned long long size = strtoull(text, &end, 0);

	if (end && (*end == 'K' || *end == 'k'))
		size *= 1024ULL;
	else if (end && (*end == 'M' || *end == 'm'))
		size *= 1024ULL * 1024ULL;
	else if (end && *end != '\0') {
		fprintf(stderr, "invalid size: %s\n", text);
		exit(1);
	}
	return (size_t)size;
}

static int page_numa_node(void *addr)
{
	int status = -1;
	void *page = addr;

	if (syscall(SYS_move_pages, 0, 1, &page, NULL, &status, 0) != 0) {
		perror("move_pages");
		return -1;
	}
	return status;
}

static void invalidate_range(void *addr, size_t len)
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

static size_t count_mismatch(const unsigned long long *buf, size_t words,
			     unsigned long long magic)
{
	size_t i;
	size_t bad = 0;

	for (i = 0; i < words; i++) {
		unsigned long long expect = magic ^ (unsigned long long)i;

		if (buf[i] != expect) {
			if (bad < 4)
				printf("mismatch at word %zu: got 0x%llx expect 0x%llx\n",
				       i, buf[i], expect);
			bad++;
		}
	}
	return bad;
}

int main(int argc, char **argv)
{
	int numa_id;
	size_t bytes = 4UL * 1024UL * 1024UL;
	size_t words;
	unsigned long mask;
	unsigned long long *host;
	unsigned long long *check = NULL;
	CUdevice device;
	CUcontext ctx;
	CUdeviceptr dev = 0;
	CUresult ret;
	int node;
	size_t bad;

	if (argc < 2) {
		fprintf(stderr, "usage: %s numa-id [size]\n", argv[0]);
		return 1;
	}
	numa_id = atoi(argv[1]);
	if (argc > 2)
		bytes = parse_size(argv[2]);
	if (numa_id < 0 || numa_id >= (int)(8 * sizeof(mask))) {
		fprintf(stderr, "numa id out of range\n");
		return 1;
	}
	if (bytes < sizeof(unsigned long long) ||
	    (bytes % sizeof(unsigned long long)) != 0) {
		fprintf(stderr, "size must be a non-zero multiple of 8\n");
		return 1;
	}
	words = bytes / sizeof(unsigned long long);
	mask = 1UL << numa_id;

	host = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
		    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (host == MAP_FAILED) {
		perror("mmap");
		return 1;
	}
	if (syscall(SYS_mbind, host, bytes, MPOL_BIND, &mask,
		    8 * sizeof(mask), MPOL_MF_MOVE | MPOL_MF_STRICT) != 0) {
		perror("mbind");
		return 1;
	}

	for (size_t i = 0; i < words; i++)
		host[i] = READ_MAGIC ^ (unsigned long long)i;

	node = page_numa_node(host);
	printf("first page numa node=%d requested=%d\n", node, numa_id);
	if (node != numa_id) {
		fprintf(stderr, "pages are not on the borrowed NUMA node\n");
		return 1;
	}
	if (mlock(host, bytes) != 0) {
		perror("mlock");
		return 1;
	}

	load_cuda();
	ret = cuInit(0);
	if (ret)
		die_cu("cuInit", ret);
	ret = cuDeviceGet(&device, 0);
	if (ret)
		die_cu("cuDeviceGet", ret);
	ret = cuDevicePrimaryCtxRetain(&ctx, device);
	if (ret)
		die_cu("cuDevicePrimaryCtxRetain", ret);
	ret = cuCtxSetCurrent(ctx);
	if (ret)
		die_cu("cuCtxSetCurrent", ret);

	ret = cuMemHostRegister(host, bytes,
				CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP);
	if (ret)
		die_cu("cuMemHostRegister borrowed memory", ret);
	ret = cuMemHostAlloc((void **)&check, bytes, 0);
	if (ret)
		die_cu("cuMemHostAlloc check", ret);
	ret = cuMemAlloc(&dev, bytes);
	if (ret)
		die_cu("cuMemAlloc", ret);

	ret = cuMemcpyHtoD(dev, host, bytes);
	if (ret)
		die_cu("GPU read of borrowed CPU memory", ret);
	ret = cuCtxSynchronize();
	if (ret)
		die_cu("cuCtxSynchronize", ret);
	ret = cuMemcpyDtoH(check, dev, bytes);
	if (ret)
		die_cu("cuMemcpyDtoH", ret);

	bad = count_mismatch(check, words, READ_MAGIC);
	if (bad) {
		printf("GPU read of borrowed CPU memory failed: %zu of %zu words differ\n",
		       bad, words);
		return 2;
	}
	printf("GPU read of borrowed CPU memory passed, numa=%d bytes=0x%zx\n",
	       numa_id, bytes);

	for (size_t i = 0; i < words; i++)
		check[i] = WRITE_MAGIC ^ (unsigned long long)i;
	ret = cuMemcpyHtoD(dev, check, bytes);
	if (ret)
		die_cu("cuMemcpyHtoD write pattern", ret);
	ret = cuMemcpyDtoH(host, dev, bytes);
	if (ret)
		die_cu("GPU write of borrowed CPU memory", ret);
	ret = cuCtxSynchronize();
	if (ret)
		die_cu("cuCtxSynchronize", ret);

	invalidate_range(host, bytes);
	bad = count_mismatch(host, words, WRITE_MAGIC);
	if (bad) {
		printf("GPU write of borrowed CPU memory failed: %zu of %zu words differ\n",
		       bad, words);
		return 2;
	}
	printf("GPU write of borrowed CPU memory passed, numa=%d bytes=0x%zx\n",
	       numa_id, bytes);

	cuMemFree(dev);
	cuMemFreeHost(check);
	cuMemHostUnregister(host);
	munlock(host, bytes);
	munmap(host, bytes);
	return 0;
}
