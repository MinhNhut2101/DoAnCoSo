"""Resample one Himawari-9 full-disk observation to the Nha Be 256x256 grid."""

import argparse
import datetime
from pathlib import Path

import numpy as np
import xarray as xr
from pyproj import CRS, Transformer
from satpy import Scene, find_files_and_readers
from pyresample.geometry import AreaDefinition

from radar_inventory import OUT, ROOT

LAT, LON = 10.6596, 106.7283
# Same azimuthal equidistant cell layout as the radar CAPPI in radar_cappi.py.
CRS_GRID = CRS.from_proj4(f"+proj=aeqd +lat_0={LAT} +lon_0={LON} +datum=WGS84 +units=m")
CELL = 1000
CHANNELS = ("B08", "B13", "B14", "B15", "B16")


def target_area(*, crs=CRS_GRID, cell=CELL, shape=(256, 256)):
    height, width = shape
    x = (np.arange(width) - (width - 1) / 2) * cell
    y = (np.arange(height) - (height - 1) / 2) * cell
    half_x, half_y = width * cell / 2, height * cell / 2
    extent = (-half_x, -half_y, half_x, half_y)
    return AreaDefinition("nha_be", "Nha Be target grid", "aeqd_wgs84",
                          crs, width, height, extent), (x, y)


def resample_channels(scene, area, axes, channels, method, radius_m):
    resampled = scene.resample(area, resampler=method, radius_of_influence=radius_m)
    kelvin = [resampled[channel].rename(channel).drop_vars("crs", errors="ignore") for channel in channels]
    if any(band.attrs.get("units") != "K" for band in kelvin):
        raise ValueError("Expected AHI brightness temperature in Kelvin")
    # pyresample returns north -> south; match the CAPPI convention.
    x, y = axes
    for band in kelvin:
        if not (np.allclose(band.x.values, x, rtol=0, atol=1e-6)
                and np.allclose(band.y.values[::-1], y, rtol=0, atol=1e-6)):
            raise ValueError("Resampled coordinates do not match target CAPPI axes")
    return xr.concat(kelvin, dim=xr.IndexVariable("channel", list(channels)),
                     join="exact").transpose("channel", "y", "x").isel(y=slice(None, None, -1))


def resample_folder(folder, *, source_files=None, method="nearest", radius_m=5000):
    files = (find_files_and_readers(reader="ahi_hsd", base_dir=str(folder)) if source_files is None
             else {"ahi_hsd": [str(path) for path in source_files]})
    scene = Scene(filenames=files, reader="ahi_hsd")
    scene.load(list(CHANNELS))
    area, axes = target_area()
    stack = resample_channels(scene, area, axes, CHANNELS, method, radius_m)
    time_params = dict(stack.attrs.get("time_parameters", {}))
    x, y = axes

    xx, yy = np.meshgrid(x, y)
    lon, lat = Transformer.from_crs(CRS_GRID, 4326, always_xy=True).transform(xx, yy)

    ds = stack.to_dataset(name="brightness_temperature")
    ds = ds.assign_coords(
        x=("x", x, {"standard_name": "projection_x_coordinate", "units": "m"}),
        y=("y", y, {"standard_name": "projection_y_coordinate", "units": "m"}),
        latitude=(("y", "x"), lat, {"units": "degrees_north"}),
        longitude=(("y", "x"), lon, {"units": "degrees_east"}),
    )
    ds["crs"] = ((), 0, CRS_GRID.to_cf())
    ds["brightness_temperature"].attrs["grid_mapping"] = "crs"
    ds["brightness_temperature"].attrs.setdefault("units", "K")

    def iso_utc(val):
        if isinstance(val, datetime.datetime):
            return val.replace(tzinfo=None).isoformat(timespec="seconds") + "Z"
        return str(val) if val is not None else ""

    def flatten(obj):  # netCDF4 only takes flat attribute types.
        for name, value in list(obj.attrs.items()):
            if not isinstance(value, (str, bytes, int, float, np.number, np.ndarray, list, tuple)):
                obj.attrs[name] = str(value)

    ds.attrs = {
        "source_folder": folder.name,
        "grid_cell_m": CELL,
        "y_orientation": "south_to_north",
        "observation_start_utc": iso_utc(time_params.get("observation_start_time")),
        "observation_end_utc": iso_utc(time_params.get("observation_end_time")),
        "nominal_start_utc": iso_utc(time_params.get("nominal_start_time")),
        "nominal_end_utc": iso_utc(time_params.get("nominal_end_time")),
    }
    for variable in ds.variables.values():
        flatten(variable)
    flatten(ds)
    return ds


def process_folder(folder, out_dir):
    ds = resample_folder(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"himawari_{folder.name}.nc"
    temp = out_dir / f"himawari_{folder.name}.tmp.nc"
    encoding = {name: {"zlib": True, "complevel": 3} for name in ds.data_vars}
    ds.to_netcdf(temp, engine="netcdf4", encoding=encoding)
    temp.replace(out)
    print("Wrote", out)
    for channel in CHANNELS:
        data = ds["brightness_temperature"].sel(channel=channel)
        valid = np.isfinite(data.values)
        print(channel, ds.attrs["observation_start_utc"], "..", ds.attrs["observation_end_utc"],
              f"valid {valid.mean() * 100:.1f}%",
              f"K range {np.nanmin(data.values):.1f}..{np.nanmax(data.values):.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "data/himawari/20250820_0000")
    parser.add_argument("--folders", type=Path, nargs="+", help="One or more Himawari slot folders")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    for folder in (args.folders or [args.folder]):
        process_folder(folder, args.out)
