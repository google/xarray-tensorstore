# Copyright 2023 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Utilities for loading TensorStore data into Xarray."""
from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import math
import os.path
import re
from typing import Any, Optional, TypeVar

import numpy as np
import packaging
import tensorstore
import xarray
from xarray.core import indexing
import zarr


__version__ = '0.3.0'  # keep in sync with setup.py


Index = TypeVar('Index', int, slice, np.ndarray, None)
XarrayData = TypeVar('XarrayData', xarray.Dataset, xarray.DataArray)


def _numpy_to_tensorstore_index(index: Index, size: int) -> Index:
  """Switch from NumPy to TensorStore indexing conventions."""
  # https://google.github.io/tensorstore/python/indexing.html#differences-compared-to-numpy-indexing
  if index is None:
    return None  # pyrefly: ignore[bad-return]
  elif isinstance(index, int):
    # Negative integers do not count from the end in TensorStore
    return index + size if index < 0 else index
  elif isinstance(index, slice):
    start = _numpy_to_tensorstore_index(index.start, size)
    stop = _numpy_to_tensorstore_index(index.stop, size)
    if stop is not None:
      # TensorStore does not allow out of bounds slicing
      stop = min(stop, size)
    return slice(start, stop, index.step)  # pyrefly: ignore[bad-return]
  else:
    assert isinstance(index, np.ndarray)
    return np.where(index < 0, index + size, index)  # pyrefly: ignore[bad-return]


@dataclasses.dataclass(frozen=True)
class _TensorStoreAdapter(indexing.ExplicitlyIndexed):
  """TensorStore array that can be wrapped by xarray.Variable.

  We use Xarray's semi-internal ExplicitlyIndexed API so that Xarray will not
  attempt to load our array into memory as a NumPy array. In the future, this
  should be supported by public Xarray APIs, as part of the refactor discussed
  in: https://github.com/pydata/xarray/issues/3981
  """

  array: tensorstore.TensorStore
  future: Optional[tensorstore.Future] = None

  @property
  def shape(self) -> tuple[int, ...]:
    return self.array.shape

  @property
  def dtype(self) -> np.dtype:
    return self.array.dtype.numpy_dtype

  @property
  def ndim(self) -> int:
    return len(self.shape)

  @property
  def size(self) -> int:
    return math.prod(self.shape)

  def __getitem__(self, key: indexing.ExplicitIndexer) -> _TensorStoreAdapter:
    index_tuple = tuple(map(_numpy_to_tensorstore_index, key.tuple, self.shape))
    if isinstance(key, indexing.OuterIndexer):
      # TODO(shoyer): fix this for newer versions of Xarray.
      # We get the error message:
      # AttributeError: '_TensorStoreAdapter' object has no attribute 'oindex'
      indexed = self.array.oindex[index_tuple]
    elif isinstance(key, indexing.VectorizedIndexer):
      indexed = self.array.vindex[index_tuple]
    else:
      assert isinstance(key, indexing.BasicIndexer)
      indexed = self.array[index_tuple]
    # Translate to the origin so repeated indexing is relative to the new bounds
    # like NumPy, not absolute like TensorStore
    translated = indexed[tensorstore.d[:].translate_to[0]]
    return type(self)(translated)

  def __setitem__(self, key: indexing.ExplicitIndexer, value) -> None:
    index_tuple = tuple(map(_numpy_to_tensorstore_index, key.tuple, self.shape))
    if isinstance(key, indexing.OuterIndexer):
      self.array.oindex[index_tuple] = value
    elif isinstance(key, indexing.VectorizedIndexer):
      self.array.vindex[index_tuple] = value
    else:
      assert isinstance(key, indexing.BasicIndexer)
      self.array[index_tuple] = value
    # Invalidate the future so that the next read will pick up the new value
    object.__setattr__(self, 'future', None)

  # xarray>2024.02.0 uses oindex and vindex properties, which are expected to
  # return objects whose __getitem__ method supports the appropriate form of
  # indexing.
  @property
  def oindex(self) -> _TensorStoreAdapter:
    return self

  @property
  def vindex(self) -> _TensorStoreAdapter:
    return self

  def transpose(self, order: tuple[int, ...]) -> _TensorStoreAdapter:
    transposed = self.array[tensorstore.d[order].transpose[:]]
    return type(self)(transposed)

  def read(self) -> _TensorStoreAdapter:
    future = self.array.read()
    return type(self)(self.array, future)

  def __array__(self, dtype: Optional[np.dtype] = None) -> np.ndarray:  # type: ignore
    future = self.array.read() if self.future is None else self.future
    return np.asarray(future.result(), dtype=dtype)

  def get_duck_array(self):
    # special method for xarray to return an in-memory (computed) representation
    return np.asarray(self)

  # Work around the missing __copy__ and __deepcopy__ methods from TensorStore,
  # which are needed for Xarray:
  # https://github.com/google/tensorstore/issues/109
  # TensorStore objects are immutable, so there's no need to actually copy them.

  def __copy__(self) -> _TensorStoreAdapter:
    return type(self)(self.array, self.future)

  def __deepcopy__(self, memo) -> _TensorStoreAdapter:
    return self.__copy__()


def _read_tensorstore(
    array: indexing.ExplicitlyIndexed,
) -> indexing.ExplicitlyIndexed:
  """Starts async reading on a TensorStore array."""
  return array.read() if isinstance(array, _TensorStoreAdapter) else array


def read(xarraydata: XarrayData, /) -> XarrayData:
  """Starts async reads on all TensorStore arrays."""
  # pylint: disable=protected-access
  if isinstance(xarraydata, xarray.Dataset):
    data = {
        name: _read_tensorstore(var.variable._data)  # pyrefly: ignore[bad-argument-type]
        for name, var in xarraydata.data_vars.items()
    }
  elif isinstance(xarraydata, xarray.DataArray):
    data = _read_tensorstore(xarraydata.variable._data)  # pyrefly: ignore[bad-argument-type]
  else:
    raise TypeError(f'argument is not a DataArray or Dataset: {xarraydata}')
  # pylint: enable=protected-access
  return xarraydata.copy(data=data)  # pyrefly: ignore[bad-argument-type]


_DEFAULT_STORAGE_DRIVER = 'file'
_INLINE_METADATA_CACHE_POOL_KEY = 'cache_pool#xarray_tensorstore_metadata'


def _resolve_metadata_cache_pool(
    context: tensorstore.Context,
    metadata_cache_pool: str | Mapping[str, Any] | None,
) -> tuple[tensorstore.Context, str | None]:
  """Resolves `metadata_cache_pool` to a shared named pool in `context`."""
  if isinstance(metadata_cache_pool, Mapping):
    child_context = tensorstore.Context(
        {_INLINE_METADATA_CACHE_POOL_KEY: dict(metadata_cache_pool)},
        parent=context,
    )
    return child_context, _INLINE_METADATA_CACHE_POOL_KEY
  return context, metadata_cache_pool


def _zarr_spec_from_path(path: str, zarr_format: int):
  if re.match(r'\w+\://', path):  # path is a URI
    kv_store = path
  else:
    kv_store = {'driver': _DEFAULT_STORAGE_DRIVER, 'path': path}
  return {'driver': f'zarr{zarr_format}', 'kvstore': kv_store}


def _raise_if_mask_and_scale_used_for_data_vars(ds: xarray.Dataset):
  """Check a dataset for data variables that would need masking or scaling."""
  advice = (
      'Consider re-opening with xarray_tensorstore.open_zarr(..., '
      'mask_and_scale=False), or falling back to use xarray.open_zarr().'
  )
  for k in ds:
    encoding = ds[k].encoding
    for attr in ['_FillValue', 'missing_value']:
      fill_value = encoding.get(attr, np.nan)
      if fill_value == fill_value:  # pylint: disable=comparison-with-itself
        raise ValueError(
            f'variable {k} has non-NaN fill value, which is not supported by'
            f' xarray-tensorstore: {fill_value}. {advice}'
        )
    for attr in ['scale_factor', 'add_offset']:
      if attr in encoding:
        raise ValueError(
            f'variable {k} uses scale/offset encoding, which is not supported'
            f' by xarray-tensorstore: {encoding}. {advice}'
        )


def _get_zarr_format(path: str) -> int:
  """Returns the Zarr format of the given path."""
  if packaging.version.parse(zarr.__version__).major >= 3:
    return zarr.open_group(path, mode='r').metadata.zarr_format
  else:
    return 2


def _open_tensorstore_arrays(
    path: str,
    names: list[str],
    group: zarr.Group | None,
    zarr_format: int,
    write: bool,
    context: tensorstore.Context | None = None,
    recheck_cached_data: tensorstore.RecheckCacheOption | None = None,
    recheck_cached_metadata: tensorstore.RecheckCacheOption | None = None,
    metadata_cache_pool: str | None = None,
) -> dict[str, tensorstore.Future]:
  """Open all arrays in a Zarr group using TensorStore."""
  specs = {
      k: _zarr_spec_from_path(os.path.join(path, k), zarr_format) for k in names
  }

  if metadata_cache_pool is not None:
    for spec in specs.values():
      spec['metadata_cache_pool'] = metadata_cache_pool

  assume_metadata = False
  if packaging.version.parse(zarr.__version__).major >= 3 and group is not None:
    consolidated_metadata = group.metadata.consolidated_metadata
    if consolidated_metadata is not None:
      assume_metadata = True
      for name in names:
        metadata = consolidated_metadata.metadata[name].to_dict()
        metadata.pop('attributes', None)  # not supported by TensorStore
        specs[name]['metadata'] = metadata

  array_futures = {}
  for k, spec in specs.items():
    array_futures[k] = tensorstore.open(
        spec,
        read=True,
        write=write,
        open=True,
        context=context,
        assume_metadata=assume_metadata,
        recheck_cached_data=recheck_cached_data,
        recheck_cached_metadata=recheck_cached_metadata,
    )
  return array_futures


def open_zarr(
    path: str,
    *,
    context: tensorstore.Context | None = None,
    mask_and_scale: bool = True,
    write: bool = False,
    consolidated: bool | None = None,
    recheck_cached_data: tensorstore.RecheckCacheOption | None = None,
    recheck_cached_metadata: tensorstore.RecheckCacheOption | None = None,
    metadata_cache_pool: str | Mapping[str, Any] | None = None,
) -> xarray.Dataset:
  """Open an xarray.Dataset from Zarr using TensorStore.

  For best performance, explicitly call `read()` to asynchronously load data
  in parallel. Otherwise, xarray's `.compute()` method will load each variable's
  data in sequence.

  Example usage:

    import xarray_tensorstore

    ds = xarray_tensorstore.open_zarr(path)

    # indexing & transposing is lazy
    example = ds.sel(time='2020-01-01').transpose('longitude', 'latitude', ...)

    # start reading data asynchronously
    read_example = xarray_tensorstore.read(example)

    # blocking conversion of the data into NumPy arrays
    numpy_example = read_example.compute()

  Args:
    path: path or URI to Zarr group to open.
    context: TensorStore configuration options to use when opening arrays.
    mask_and_scale: if True (default), attempt to apply masking and scaling like
      xarray.open_zarr(). This is only supported for coordinate variables and
      otherwise will raise an error.
    write: Allow write access. Defaults to False.
    consolidated: If True, read consolidated metadata. By default, an attempt to
      use consolidated metadata is made with a fallback to non-consolidated
      metadata, like in Xarray.
    recheck_cached_data: Time after which cached data (including Zarr v3 shard
      indices) is assumed to be fresh, passed to `tensorstore.open`. Defaults to
      None (TensorStore default, i.e., revalidate on every read). Use `'open'`
      or `False` together with `metadata_cache_pool` to cache Zarr v3 shard
      indices without caching data chunks.
    recheck_cached_metadata: Time after which cached metadata is assumed to be
      fresh, passed to `tensorstore.open`. Defaults to None (TensorStore
      default, i.e., `'open'`).
    metadata_cache_pool: Optional TensorStore `metadata_cache_pool` spec (either
      a context resource reference such as `'cache_pool#metadata'` or a config
      mapping such as `{'total_bytes_limit': 64 * 1024 * 1024}`). Mapping
      configs are bound to a single shared named resource in a child context so
      all variables share one bounded pool. Used by TensorStore for metadata and
      Zarr v3 shard indices independently of the data `cache_pool`.

  Returns:
    Dataset with all data variables opened via TensorStore.
  """
  # We use xarray.open_zarr (which uses Zarr Python internally) to open the
  # initial version of the dataset for a few reasons:
  # 1. TensorStore does not support Zarr groups or array attributes, which we
  #    need to open in the xarray.Dataset. We use Zarr Python instead of
  #    parsing the raw Zarr metadata files ourselves.
  # 2. TensorStore doesn't support non-standard Zarr dtypes like UTF-8 strings.
  # 3. Xarray's open_zarr machinery does some pre-processing (e.g., from numeric
  #    to datetime64 dtypes) that we would otherwise need to invoke explicitly
  #    via xarray.decode_cf().
  #
  # Fortunately (2) and (3) are most commonly encountered on small coordinate
  # arrays, for which the performance advantages of TensorStore are irrelevant.

  if context is None:
    context = tensorstore.Context()
  context, resolved_metadata_cache_pool = _resolve_metadata_cache_pool(
      context, metadata_cache_pool
  )

  # Open Xarray's backends.ZarrStore directly so we can get access to the
  # underlying Zarr group's consolidated metadata.
  store = xarray.backends.ZarrStore.open_group(
      path, consolidated=consolidated
  )
  group = store.zarr_group
  ds = xarray.open_dataset(
      filename_or_obj='',  # ignored in favor of store=
      chunks=None,  # avoid using dask
      mask_and_scale=mask_and_scale,
      store=store,
      engine='zarr',
  )

  if mask_and_scale:
    # Data variables get replaced below with _TensorStoreAdapter arrays, which
    # don't get masked or scaled. Raising an error avoids surprising users with
    # incorrect data values.
    _raise_if_mask_and_scale_used_for_data_vars(ds)

  zarr_format = _get_zarr_format(path)
  array_futures = _open_tensorstore_arrays(
      path,
      list(ds),  # pyrefly: ignore[bad-argument-type]
      group,
      zarr_format,
      write=write,
      context=context,
      recheck_cached_data=recheck_cached_data,
      recheck_cached_metadata=recheck_cached_metadata,
      metadata_cache_pool=resolved_metadata_cache_pool,
  )
  arrays = {k: v.result() for k, v in array_futures.items()}
  new_data = {k: _TensorStoreAdapter(v) for k, v in arrays.items()}

  return ds.copy(data=new_data)


def _tensorstore_open_concatenated_zarrs(
    paths: list[str],
    data_vars: list[str],
    concat_axes: list[int],
    context: tensorstore.Context,
    recheck_cached_data: tensorstore.RecheckCacheOption | None = None,
    recheck_cached_metadata: tensorstore.RecheckCacheOption | None = None,
    metadata_cache_pool: str | None = None,
) -> dict[str, tensorstore.TensorStore]:
  """Open multiple zarrs with TensorStore.

  Args:
    paths: List of paths to zarr stores.
    data_vars: List of data variable names to open.
    concat_axes: List of axes along which to concatenate the data variables.
    context: TensorStore context.
    recheck_cached_data: Optional `recheck_cached_data` option for TensorStore.
    recheck_cached_metadata: Optional `recheck_cached_metadata` option for
      TensorStore.
    metadata_cache_pool: Optional `metadata_cache_pool` spec for TensorStore.

  Returns:
    Dictionary of data variable names to concatenated TensorStore arrays.
  """
  # Open all arrays in all datasets using tensorstore
  arrays_list = []
  for path in paths:
    zarr_format = _get_zarr_format(path)
    # TODO(shoyer): Figure out how to support opening concatenated Zarrs with
    # consolidated metadata. xarray.open_mfdataset() doesn't support opening
    # from an existing store, so we'd have to replicate that functionality for
    # figuring out the structure of the concatenated dataset.
    group = None
    array_futures = _open_tensorstore_arrays(
        path,
        data_vars,
        group,
        zarr_format,
        write=False,
        context=context,
        recheck_cached_data=recheck_cached_data,
        recheck_cached_metadata=recheck_cached_metadata,
        metadata_cache_pool=metadata_cache_pool,
    )
    arrays_list.append(array_futures)

  # Concatenate the tensorstore arrays
  arrays = {}
  for k, axis in zip(data_vars, concat_axes, strict=True):
    datasets = [array_futures[k].result() for array_futures in arrays_list]
    arrays[k] = tensorstore.concat(datasets, axis=axis)

  return arrays


def open_concatenated_zarrs(
    paths: list[str],
    concat_dim: str,
    *,
    context: tensorstore.Context | None = None,
    mask_and_scale: bool = True,
    recheck_cached_data: tensorstore.RecheckCacheOption | None = None,
    recheck_cached_metadata: tensorstore.RecheckCacheOption | None = None,
    metadata_cache_pool: str | Mapping[str, Any] | None = None,
) -> xarray.Dataset:
  """Open an xarray.Dataset whilst concatenating multiple Zarr using TensorStore.

  Notes:
    This function depends on the Dask package.

  Args:
    paths: List of paths to zarr stores.
    concat_dim: Dimension along which to concatenate the data variables.
    context: TensorStore context.
    mask_and_scale: Whether to mask and scale the data.
    recheck_cached_data: Optional `recheck_cached_data` option for TensorStore.
    recheck_cached_metadata: Optional `recheck_cached_metadata` option for
      TensorStore.
    metadata_cache_pool: Optional `metadata_cache_pool` spec for TensorStore.

  Returns:
    Concatentated Dataset with all data variables opened via TensorStore.
  """
  if context is None:
    context = tensorstore.Context()
  context, resolved_metadata_cache_pool = _resolve_metadata_cache_pool(
      context, metadata_cache_pool
  )

  ds = xarray.open_mfdataset(
      paths,
      concat_dim=concat_dim,
      combine='nested',
      mask_and_scale=mask_and_scale,
      engine='zarr',
  )

  if mask_and_scale:
    # Data variables get replaced below with _TensorStoreAdapter arrays, which
    # don't get masked or scaled. Raising an error avoids surprising users with
    # incorrect data values.
    _raise_if_mask_and_scale_used_for_data_vars(ds)

  data_vars = list(ds.data_vars)
  concat_axes = [ds[v].dims.index(concat_dim) for v in data_vars]
  arrays = _tensorstore_open_concatenated_zarrs(
      paths,
      data_vars,
      concat_axes,
      context,
      recheck_cached_data=recheck_cached_data,
      recheck_cached_metadata=recheck_cached_metadata,
      metadata_cache_pool=resolved_metadata_cache_pool,
  )
  new_data = {k: _TensorStoreAdapter(v) for k, v in arrays.items()}

  return ds.copy(data=new_data)
