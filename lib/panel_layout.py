"""Reorder an ancestor VCZ by genomic support for focal reference preparation."""

import argparse
import concurrent.futures as cf
import functools
import logging
import pathlib
import tempfile

import numpy as np
import tsinfer
import zarr

logger = logging.getLogger(__name__)


def _support_order(panel, site_chunk_size):
    positions = panel["variant_position"][:]
    starts = np.searchsorted(positions, panel["sample_start_position"][:])
    stops = np.searchsorted(positions, panel["sample_end_position"][:])
    first = starts // site_chunk_size
    last = (stops - 1) // site_chunk_size
    return np.lexsort((starts, last, first))


def _create_array(group, name, source):
    encoding = {}
    if source.serializer is not None:
        encoding["serializer"] = source.serializer
        encoding["dimension_names"] = source.metadata.dimension_names
    return group.create_array(
        name,
        shape=source.shape,
        dtype=source.metadata.dtype,
        chunks=source.chunks,
        fill_value=source.fill_value,
        attributes=source.attrs.asdict(),
        filters=source.filters,
        compressors=source.compressors,
        config={"write_empty_chunks": False},
        **encoding,
    )


def _read_columns(genotypes, row_block, staging, column_block):
    first = column_block * genotypes.chunks[1]
    calls = genotypes.blocks[row_block, column_block, 0]
    stop = first + calls.shape[1]
    staging[first:stop] = calls[:, :, 0].T


def _write_columns(genotypes, row_block, staging, order, column_block):
    width = genotypes.chunks[1]
    first = column_block * width
    columns = order[first : first + width]
    calls = staging[columns].T
    genotypes.blocks[row_block, column_block, 0] = calls[:, :, None]


def _copy_genotypes(source, target, order, staging_path, workers):
    if source.size == 0:
        return
    height = source.chunks[0]
    num_sites, num_columns, _ = source.shape
    column_blocks = range(source.cdata_shape[1])
    # Stage one physical site band on disk. Source and target workers each
    # access disjoint column blocks, and each source chunk is read once.
    staging = np.memmap(
        staging_path, mode="w+", dtype=source.dtype, shape=(num_columns, height)
    )
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for row_block, first in enumerate(range(0, num_sites, height)):
            rows = min(height, num_sites - first)
            band = staging[:, :rows]
            read = functools.partial(_read_columns, source, row_block, band)
            write = functools.partial(_write_columns, target, row_block, band, order)
            for _ in pool.map(read, column_blocks):
                pass
            for _ in pool.map(write, column_blocks):
                pass
    del read, write, band, staging


def group_ancestors(source_path: pathlib.Path, output_path: pathlib.Path, workers: int):
    """Write a new haploid ancestor VCZ with neighbouring support ranges together.

    Keep sample IDs and their original tie-break order. Temporary storage for
    the permutation is one site chunk by the number of ancestors. The output
    can be used with the same matched ancestor tree sequence.
    """
    source_path = source_path.expanduser().resolve(strict=True)
    output_path = output_path.expanduser()
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(output_path)
    panel = tsinfer.vcz.open_store(source_path)
    calls = panel["call_genotype"]
    if calls.shape[2] != 1:
        raise ValueError("Support grouping requires a haploid ancestor panel")
    order = _support_order(panel, calls.chunks[0])
    original_order = np.arange(len(order))
    if "sample_original_index" in panel:
        original_order = panel["sample_original_index"][:]
    with tempfile.TemporaryDirectory(
        dir=output_path.parent, prefix=".grouping_"
    ) as temporary:
        workspace = pathlib.Path(temporary)
        output = workspace / "panel.zarr"
        grouped = zarr.create_group(
            store=output,
            zarr_format=panel.metadata.zarr_format,
            attributes=panel.attrs.asdict(),
        )
        for name, array in panel.arrays():
            if name in ("call_genotype", "sample_original_index"):
                continue
            copied = _create_array(grouped, name, array)
            dimensions = array.attrs.get("_ARRAY_DIMENSIONS")
            if dimensions is None:
                dimensions = array.metadata.dimension_names
            values = array[:]
            if "samples" in dimensions:
                axis = dimensions.index("samples")
                values = np.take(values, order, axis=axis)
            copied[:] = values
        grouped.create_array(
            "sample_original_index",
            data=original_order[order],
            chunks=(calls.chunks[1],),
            attributes={"_ARRAY_DIMENSIONS": ["samples"]},
        )
        target = _create_array(grouped, "call_genotype", calls)
        _copy_genotypes(calls, target, order, workspace / "site_band.bin", workers)
        output.rename(output_path)
    logger.info(
        "Wrote %d support-grouped ancestor columns to %s", len(order), output_path
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    group_ancestors(args.source, args.output, args.workers)


if __name__ == "__main__":
    main()
