/*
 * Write a known pattern into fd-type OBMM memory with a non-cacheable mapping.
 * Run this on the importer after:
 *   ubsectl create memory -t fd -s 128M -n gpu_fd
 *
 * Build:
 *   gcc -O2 -o obmm_gpu_fd_write obmm_gpu_fd_write.c
 *
 * Run:
 *   ./obmm_gpu_fd_write 1,2,3
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

#define GPU_TEST_MAGIC 0x4750554d454d3031ULL
#define MAX_IDS 64

struct mapped_region {
	int fd;
	size_t size;
	unsigned long long *buf;
};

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

static int parse_ids(const char *text, int *ids, int *count)
{
	char *copy = strdup(text);
	char *token;
	char *save = NULL;
	int n = 0;

	if (!copy)
		return -1;

	for (token = strtok_r(copy, ",", &save); token; token = strtok_r(NULL, ",", &save)) {
		if (n >= MAX_IDS) {
			free(copy);
			return -1;
		}
		ids[n++] = atoi(token);
	}
	free(copy);
	*count = n;
	return n > 0 ? 0 : -1;
}

int main(int argc, char **argv)
{
	int ids[MAX_IDS];
	int count = 0;
	int i;
	struct mapped_region regions[MAX_IDS];
	unsigned long long word = 0;

	if (argc != 2) {
		fprintf(stderr, "usage: %s mem-id[,mem-id...]\n", argv[0]);
		return 1;
	}
	if (parse_ids(argv[1], ids, &count) != 0) {
		fprintf(stderr, "invalid mem-id list: %s\n", argv[1]);
		return 1;
	}

	memset(regions, 0, sizeof(regions));
	for (i = 0; i < count; i++) {
		char path[64];
		size_t size = 0;

		if (read_region_size(ids[i], &size) != 0)
			return 1;
		if (size == 0 || (size % sizeof(unsigned long long)) != 0) {
			fprintf(stderr, "invalid size for mem-id %d\n", ids[i]);
			return 1;
		}

		snprintf(path, sizeof(path), "/dev/obmm_shmdev%d", ids[i]);
		regions[i].fd = open(path, O_RDWR | O_SYNC);
		if (regions[i].fd < 0) {
			perror(path);
			return 1;
		}

		regions[i].buf = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED,
				      regions[i].fd, 0);
		if (regions[i].buf == MAP_FAILED) {
			perror("mmap");
			return 1;
		}
		regions[i].size = size;
		printf("mapped %s size=0x%zx with O_SYNC\n", path, size);
	}

	for (i = 0; i < count; i++) {
		size_t words = regions[i].size / sizeof(unsigned long long);
		size_t j;

		for (j = 0; j < words; j++)
			regions[i].buf[j] = GPU_TEST_MAGIC ^ word++;
	}
	__asm__ volatile("dsb sy" ::: "memory");

	/* A non-posted read helps the previous writes become visible. */
	printf("wrote %llu words, first=0x%llx last=0x%llx\n",
	       word, regions[0].buf[0],
	       regions[count - 1].buf[regions[count - 1].size / sizeof(unsigned long long) - 1]);
	printf("keep this process running, then read the GPU buffer on the exporter\n");
	printf("press Enter to unmap and exit\n");
	fflush(stdout);
	getchar();

	for (i = 0; i < count; i++) {
		munmap(regions[i].buf, regions[i].size);
		close(regions[i].fd);
	}
	return 0;
}
