/*
 * Check that the local GPU can read and write local CPU memory.
 * This does not use OBMM or UB. Run it on the GPU node first.
 *
 * Build:
 *   gcc -O2 -o obmm_gpu_host_local obmm_gpu_host_local.c -ldl
 *
 * Run:
 *   ./obmm_gpu_host_local
 *   ./obmm_gpu_host_local 4M
 */

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define READ_MAGIC 0x4350554d454d3031ULL
#define WRITE_MAGIC 0x4750555752495445ULL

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
	size_t bytes = 4UL * 1024UL * 1024UL;
	size_t words;
	unsigned long long *host = NULL;
	unsigned long long *check = NULL;
	CUdevice device;
	CUcontext ctx;
	CUdeviceptr dev = 0;
	CUresult ret;
	size_t bad;

	if (argc > 1)
		bytes = parse_size(argv[1]);
	if (bytes < sizeof(unsigned long long) ||
	    (bytes % sizeof(unsigned long long)) != 0) {
		fprintf(stderr, "size must be a non-zero multiple of 8\n");
		return 1;
	}
	words = bytes / sizeof(unsigned long long);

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

	ret = cuMemHostAlloc((void **)&host, bytes, 0);
	if (ret)
		die_cu("cuMemHostAlloc host", ret);
	ret = cuMemHostAlloc((void **)&check, bytes, 0);
	if (ret)
		die_cu("cuMemHostAlloc check", ret);
	ret = cuMemAlloc(&dev, bytes);
	if (ret)
		die_cu("cuMemAlloc", ret);

	for (size_t i = 0; i < words; i++)
		host[i] = READ_MAGIC ^ (unsigned long long)i;

	ret = cuMemcpyHtoD(dev, host, bytes);
	if (ret)
		die_cu("GPU read of local CPU memory", ret);
	ret = cuCtxSynchronize();
	if (ret)
		die_cu("cuCtxSynchronize", ret);
	ret = cuMemcpyDtoH(check, dev, bytes);
	if (ret)
		die_cu("cuMemcpyDtoH", ret);

	bad = count_mismatch(check, words, READ_MAGIC);
	if (bad) {
		printf("local GPU read of CPU memory failed: %zu of %zu words differ\n",
		       bad, words);
		return 2;
	}
	printf("local GPU read of CPU memory passed, bytes=0x%zx\n", bytes);

	for (size_t i = 0; i < words; i++)
		check[i] = WRITE_MAGIC ^ (unsigned long long)i;
	ret = cuMemcpyHtoD(dev, check, bytes);
	if (ret)
		die_cu("cuMemcpyHtoD write pattern", ret);
	ret = cuMemcpyDtoH(host, dev, bytes);
	if (ret)
		die_cu("GPU write of local CPU memory", ret);
	ret = cuCtxSynchronize();
	if (ret)
		die_cu("cuCtxSynchronize", ret);

	bad = count_mismatch(host, words, WRITE_MAGIC);
	if (bad) {
		printf("local GPU write of CPU memory failed: %zu of %zu words differ\n",
		       bad, words);
		return 2;
	}
	printf("local GPU write of CPU memory passed, bytes=0x%zx\n", bytes);

	cuMemFree(dev);
	cuMemFreeHost(check);
	cuMemFreeHost(host);
	return 0;
}
