/*
 * Check that the local GPU can read and write remote CPU memory imported as
 * an OBMM fd. Use this after share attach or fd borrow, then pass the mem-id.
 *
 * Build:
 *   gcc -O2 -o obmm_gpu_host_fd obmm_gpu_host_fd.c -ldl
 *
 * Run on the importer:
 *   ./obmm_gpu_host_fd 1
 *   ./obmm_gpu_host_fd 1 4M
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

#define READ_MAGIC 0x4350554d454d3031ULL
#define WRITE_MAGIC 0x4750555752495445ULL
#define CU_MEMHOSTREGISTER_PORTABLE 0x01
#define CU_MEMHOSTREGISTER_DEVICEMAP 0x02

#define OBMM_SHM_MEM_NORMAL 0x1
#define OBMM_SHM_MEM_READWRITE 0x8
#define OBMM_SHM_CACHE_WB_INVAL 0x2

struct obmm_cmd_update_range {
	unsigned long long start;
	unsigned long long end;
	unsigned char mem_state;
	unsigned char cache_ops;
} __attribute__((aligned(8)));

#define OBMM_SHMDEV_UPDATE_RANGE _IOW('X', 0, struct obmm_cmd_update_range)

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

static int read_region_size(int mem_id, size_t *size)
{
	char path[128];
	FILE *fp;
	unsigned long long value;
	const char *candidates[] = {
		"/sys/devices/obmm/obmm_shmdev%d/size",
		"/sys/devices/virtual/obmm/obmm_shmdev%d/size",
	};
	size_t i;

	for (i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
		snprintf(path, sizeof(path), candidates[i], mem_id);
		fp = fopen(path, "r");
		if (!fp)
			continue;
		if (fscanf(fp, "%llx", &value) == 1) {
			fclose(fp);
			*size = (size_t)value;
			return 0;
		}
		fclose(fp);
	}

	fprintf(stderr, "cannot read size of obmm_shmdev%d\n", mem_id);
	return -1;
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
	int mem_id;
	int fd;
	int cacheable = 0;
	size_t region_size = 0;
	size_t bytes = 4UL * 1024UL * 1024UL;
	size_t words;
	unsigned long long *host;
	unsigned long long *check = NULL;
	char path[64];
	CUdevice device;
	CUcontext ctx;
	CUdeviceptr dev = 0;
	CUresult ret;
	size_t bad;

	if (argc < 2) {
		fprintf(stderr, "usage: %s mem-id [size]\n", argv[0]);
		return 1;
	}
	mem_id = atoi(argv[1]);
	if (argc > 2)
		bytes = parse_size(argv[2]);
	if (bytes < sizeof(unsigned long long) ||
	    (bytes % sizeof(unsigned long long)) != 0 ||
	    (bytes % 4096) != 0) {
		fprintf(stderr, "size must be a non-zero multiple of 4KB\n");
		return 1;
	}
	if (read_region_size(mem_id, &region_size) != 0)
		return 1;
	if (bytes > region_size) {
		fprintf(stderr, "size 0x%zx exceeds shmdev size 0x%zx\n",
			bytes, region_size);
		return 1;
	}
	words = bytes / sizeof(unsigned long long);

	snprintf(path, sizeof(path), "/dev/obmm_shmdev%d", mem_id);
	fd = open(path, O_RDWR | O_SYNC);
	if (fd < 0 && errno == EPERM) {
		printf("%s rejected O_SYNC, falling back to cacheable mapping\n", path);
		fd = open(path, O_RDWR);
		cacheable = 1;
	}
	if (fd < 0) {
		perror(path);
		return 1;
	}

	if (cacheable) {
		struct obmm_cmd_update_range range;

		host = mmap(NULL, region_size, PROT_NONE, MAP_SHARED, fd, 0);
		if (host == MAP_FAILED) {
			perror("mmap");
			return 1;
		}
		range.start = (unsigned long long)(uintptr_t)host;
		range.end = range.start + region_size;
		range.mem_state = OBMM_SHM_MEM_NORMAL | OBMM_SHM_MEM_READWRITE;
		range.cache_ops = OBMM_SHM_CACHE_WB_INVAL;
		if (ioctl(fd, OBMM_SHMDEV_UPDATE_RANGE, &range) != 0) {
			perror("set cacheable readwrite");
			return 1;
		}
		printf("mapped %s size=0x%zx cacheable\n", path, region_size);
	} else {
		host = mmap(NULL, region_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
		if (host == MAP_FAILED) {
			perror("mmap");
			return 1;
		}
		printf("mapped %s size=0x%zx with O_SYNC\n", path, region_size);
	}

	for (size_t i = 0; i < words; i++)
		host[i] = READ_MAGIC ^ (unsigned long long)i;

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
		die_cu("cuMemHostRegister shared memory", ret);
	ret = cuMemHostAlloc((void **)&check, bytes, 0);
	if (ret)
		die_cu("cuMemHostAlloc check", ret);
	ret = cuMemAlloc(&dev, bytes);
	if (ret)
		die_cu("cuMemAlloc", ret);

	ret = cuMemcpyHtoD(dev, host, bytes);
	if (ret)
		die_cu("GPU read of shared CPU memory", ret);
	ret = cuCtxSynchronize();
	if (ret)
		die_cu("cuCtxSynchronize", ret);
	ret = cuMemcpyDtoH(check, dev, bytes);
	if (ret)
		die_cu("cuMemcpyDtoH", ret);

	bad = count_mismatch(check, words, READ_MAGIC);
	if (bad) {
		printf("GPU read of shared CPU memory failed: %zu of %zu words differ\n",
		       bad, words);
		return 2;
	}
	printf("GPU read of shared CPU memory passed, mem-id=%d bytes=0x%zx\n",
	       mem_id, bytes);

	for (size_t i = 0; i < words; i++)
		check[i] = WRITE_MAGIC ^ (unsigned long long)i;
	ret = cuMemcpyHtoD(dev, check, bytes);
	if (ret)
		die_cu("cuMemcpyHtoD write pattern", ret);
	ret = cuMemcpyDtoH(host, dev, bytes);
	if (ret)
		die_cu("GPU write of shared CPU memory", ret);
	ret = cuCtxSynchronize();
	if (ret)
		die_cu("cuCtxSynchronize", ret);

	invalidate_range(host, bytes);
	bad = count_mismatch(host, words, WRITE_MAGIC);
	if (bad) {
		printf("GPU write of shared CPU memory failed: %zu of %zu words differ\n",
		       bad, words);
		return 2;
	}
	printf("GPU write of shared CPU memory passed, mem-id=%d bytes=0x%zx\n",
	       mem_id, bytes);

	cuMemFree(dev);
	cuMemFreeHost(check);
	cuMemHostUnregister(host);
	munmap(host, region_size);
	close(fd);
	return 0;
}
