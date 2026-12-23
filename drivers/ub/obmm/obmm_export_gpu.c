// SPDX-License-Identifier: GPL-2.0+
/*
 * Test path: export a CUDA buffer whose virtual address is hardcoded below.
 * The CUDA program must keep that allocation alive until unexport.
 */

#include <linux/kernel.h>
#include <linux/module.h>
#include <linux/dma-mapping.h>
#include <linux/scatterlist.h>
#include <linux/slab.h>

#include "obmm_core.h"
#include "obmm_export.h"

/*
 * Test switch. Change to 1, rebuild obmm.ko and reload it.
 * 0 keeps the original host memory-pool export.
 * 1 exports the GPU buffer described by the two values below.
 */
int obmm_export_use_gpu = 0;

/* Paste the aligned GPU virtual address printed by obmm_gpu_alloc. */
unsigned long long obmm_gpu_export_va = 0;

/* Paste the byte length printed by obmm_gpu_alloc. It must equal the export size. */
unsigned long long obmm_gpu_export_len = 0;

#define OBMM_GPU_PAGE_SHIFT_64K 16
#define OBMM_GPU_PAGE_SIZE_64K (1UL << OBMM_GPU_PAGE_SHIFT_64K)

/* Layout matches NVIDIA's nvidia_p2p_page_table, version 0x00020000. */
struct obmm_nv_p2p_page {
	u64 physical_address;
	u32 wreqmb_h;
	u32 rreqmb_h;
	u32 rreqmb_0;
	u32 reserved[3];
};

struct obmm_nv_p2p_page_table {
	u32 version;
	u32 page_size;
	struct obmm_nv_p2p_page **pages;
	u32 entries;
	u8 *gpu_uuid;
	u32 flags;
};

typedef int (*obmm_nv_get_pages_persistent_t)(u64 virtual_address, u64 length,
					      struct obmm_nv_p2p_page_table **page_table,
					      u32 flags);
typedef int (*obmm_nv_put_pages_persistent_t)(u64 virtual_address,
					      struct obmm_nv_p2p_page_table *page_table,
					      u32 flags);

/* symbol_get() needs a declaration. These symbols come from nvidia.ko. */
int nvidia_p2p_get_pages_persistent(u64 virtual_address, u64 length,
				    struct obmm_nv_p2p_page_table **page_table,
				    u32 flags);
int nvidia_p2p_put_pages_persistent(u64 virtual_address,
				    struct obmm_nv_p2p_page_table *page_table,
				    u32 flags);

bool obmm_export_gpu_enabled(void)
{
	return obmm_export_use_gpu == 1;
}

static size_t obmm_nv_page_size(u32 page_size_type)
{
	switch (page_size_type) {
	case 0:
		return PAGE_SIZE;
	case 1:
		return OBMM_GPU_PAGE_SIZE_64K;
	case 2:
		return OBMM_GPU_PAGE_SIZE_64K * 2;
	default:
		return 0;
	}
}

static int obmm_gpu_check_contig(struct obmm_nv_p2p_page_table *table, size_t page_size,
				 phys_addr_t *pa_base)
{
	u32 i;
	phys_addr_t expected;

	if (!table->entries || !table->pages || !table->pages[0])
		return -EINVAL;

	*pa_base = table->pages[0]->physical_address;
	expected = *pa_base;
	for (i = 0; i < table->entries; i++) {
		if (!table->pages[i]) {
			pr_err("obmm_export_gpu: page table entry %u is NULL\n", i);
			return -EINVAL;
		}
		pr_info("obmm_export_gpu: page[%u] pa=0x%llx\n", i,
			table->pages[i]->physical_address);
		if (table->pages[i]->physical_address != expected) {
			pr_err("obmm_export_gpu: GPU pages are not physically contiguous at entry %u\n",
			       i);
			return -EOPNOTSUPP;
		}
		expected += page_size;
	}
	return 0;
}

int alloc_export_memory_gpu(struct obmm_export_region *e_reg)
{
	obmm_nv_get_pages_persistent_t get_pages;
	struct obmm_nv_p2p_page_table *table = NULL;
	size_t page_size;
	phys_addr_t pa_base;
	int ret;

	if (!obmm_gpu_export_va || !obmm_gpu_export_len) {
		pr_err("obmm_export_gpu: set obmm_gpu_export_va and obmm_gpu_export_len first\n");
		return -EINVAL;
	}
	if (!IS_ALIGNED(obmm_gpu_export_va, OBMM_GPU_PAGE_SIZE_64K) ||
	    !IS_ALIGNED(obmm_gpu_export_len, OBMM_GPU_PAGE_SIZE_64K)) {
		pr_err("obmm_export_gpu: va and length must be 64KB aligned\n");
		return -EINVAL;
	}
	if (e_reg->region.mem_size != obmm_gpu_export_len) {
		pr_err("obmm_export_gpu: export size 0x%llx does not match hardcoded length 0x%llx\n",
		       e_reg->region.mem_size, obmm_gpu_export_len);
		return -EINVAL;
	}

	get_pages = symbol_get(nvidia_p2p_get_pages_persistent);
	if (!get_pages) {
		pr_err("obmm_export_gpu: nvidia_p2p_get_pages_persistent is unavailable\n");
		return -ENODEV;
	}

	pr_info("obmm_export_gpu: pin va=0x%llx len=0x%llx\n",
		obmm_gpu_export_va, obmm_gpu_export_len);
	ret = get_pages(obmm_gpu_export_va, obmm_gpu_export_len, &table, 0);
	symbol_put(nvidia_p2p_get_pages_persistent);
	if (ret) {
		pr_err("obmm_export_gpu: pin failed ret=%pe\n", ERR_PTR(ret));
		return ret;
	}
	if (!table || (table->version >> 16) != 2) {
		pr_err("obmm_export_gpu: unexpected page table version\n");
		ret = -EINVAL;
		goto err_put;
	}

	page_size = obmm_nv_page_size(table->page_size);
	if (!page_size) {
		pr_err("obmm_export_gpu: unsupported GPU page size type %u\n", table->page_size);
		ret = -EOPNOTSUPP;
		goto err_put;
	}

	ret = obmm_gpu_check_contig(table, page_size, &pa_base);
	if (ret)
		goto err_put;

	e_reg->from_gpu = true;
	e_reg->gpu_va = obmm_gpu_export_va;
	e_reg->gpu_page_table = table;
	e_reg->gpu_contig_pa = pa_base;
	e_reg->gpu_contig_len = obmm_gpu_export_len;
	pr_info("obmm_export_gpu: pinned pa=0x%llx len=0x%lx pages=%u page_size=0x%zx\n",
		(unsigned long long)pa_base, e_reg->gpu_contig_len, table->entries, page_size);
	return 0;

err_put:
	{
		obmm_nv_put_pages_persistent_t put_pages;

		put_pages = symbol_get(nvidia_p2p_put_pages_persistent);
		if (put_pages) {
			put_pages(obmm_gpu_export_va, table, 0);
			symbol_put(nvidia_p2p_put_pages_persistent);
		}
	}
	return ret;
}

int map_export_memory_gpu(struct obmm_export_region *e_reg)
{
	dma_addr_t dma;

	if (!e_reg->from_gpu || !e_reg->ummu_dev)
		return -EINVAL;

	dma = dma_map_resource(e_reg->ummu_dev, e_reg->gpu_contig_pa, e_reg->gpu_contig_len,
			       DMA_BIDIRECTIONAL, 0);
	if (dma_mapping_error(e_reg->ummu_dev, dma)) {
		pr_err("obmm_export_gpu: dma_map_resource failed pa=0x%llx len=0x%lx\n",
		       (unsigned long long)e_reg->gpu_contig_pa, e_reg->gpu_contig_len);
		return -EIO;
	}

	e_reg->gpu_dma = dma;
	e_reg->uba = dma;
	pr_info("obmm_export_gpu: mapped pa=0x%llx dma=0x%llx len=0x%lx\n",
		(unsigned long long)e_reg->gpu_contig_pa, (unsigned long long)dma,
		e_reg->gpu_contig_len);
	return 0;
}

void unmap_export_memory_gpu(struct obmm_export_region *e_reg)
{
	if (!e_reg->from_gpu || !e_reg->ummu_dev || !e_reg->gpu_dma)
		return;

	dma_unmap_resource(e_reg->ummu_dev, e_reg->gpu_dma, e_reg->gpu_contig_len,
			   DMA_BIDIRECTIONAL, 0);
	e_reg->gpu_dma = 0;
}

void free_export_memory_gpu(struct obmm_export_region *e_reg)
{
	obmm_nv_put_pages_persistent_t put_pages;

	if (!e_reg->from_gpu || !e_reg->gpu_page_table)
		return;

	put_pages = symbol_get(nvidia_p2p_put_pages_persistent);
	if (!put_pages) {
		pr_err("obmm_export_gpu: nvidia_p2p_put_pages_persistent is unavailable\n");
		return;
	}
	put_pages(e_reg->gpu_va, e_reg->gpu_page_table, 0);
	symbol_put(nvidia_p2p_put_pages_persistent);
	e_reg->gpu_page_table = NULL;
	pr_info("obmm_export_gpu: unpinned va=0x%llx\n", e_reg->gpu_va);
}
