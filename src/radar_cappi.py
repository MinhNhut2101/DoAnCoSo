"""Create one daily NetCDF of Nha Be constant-altitude reflectivity."""

import argparse
import csv
from datetime import timedelta
from pathlib import Path

import numpy as np
import xarray as xr
import xradar
from pyproj import CRS, Geod, Transformer
from xradar.io.backends.iris import IrisRawFile

from radar_inventory import OUT, RAW, save_csv

LAT, LON = 10.6596, 106.7283
CRS_GRID = CRS.from_proj4(f"+proj=aeqd +lat_0={LAT} +lon_0={LON} +datum=WGS84 +units=m")
EARTH = 6371000 * 4 / 3  # Effective Earth radius for standard beam propagation.
MOMENT = "DB_DBZ2"


def target_geometry(cell, site):
    axis = (np.arange(256) - 127.5) * cell
    x, y = np.meshgrid(axis, axis)
    lon, lat = Transformer.from_crs(CRS_GRID, 4326, always_xy=True).transform(x, y)
    az, _, arc = Geod(ellps="WGS84").inv(np.full_like(x, site[0]), np.full_like(y, site[1]), lon, lat)
    return axis, lon, lat, az % 360, arc / EARTH


def sample_sweep(data, az_grid, arc, site_alt, first, step):
    # Closest observed ray on a circle. A ray may represent at most +/- 1 degree.
    azimuth = np.asarray(data["azimuth"]) % 360
    order = np.argsort(azimuth)
    sorted_az = azimuth[order]
    k = np.searchsorted(sorted_az, az_grid)
    left, right = (k - 1) % len(order), k % len(order)
    dl = (az_grid - sorted_az[left]) % 360
    dr = (sorted_az[right] - az_grid) % 360
    ray = order[np.where(dl <= dr, left, right)]
    elev = np.deg2rad(data["elevation"][ray])
    # Invert the curved beam path at the ground arc of each target pixel.
    slant = (EARTH + site_alt) * np.sin(arc) / np.cos(elev + arc)
    height = (EARTH + site_alt) * np.cos(elev) / np.cos(elev + arc) - EARTH
    gate = np.rint((slant - first) / step).astype(int)
    field = np.ma.filled(data[MOMENT], np.nan)
    valid = ((np.minimum(dl, dr) <= 1) & (gate >= 0) & (gate < field.shape[1])
             & (gate < data["rbins"][ray]))
    values = field[ray, np.clip(gate, 0, field.shape[1] - 1)]
    return np.where(valid, height, np.nan), np.where(valid, values, np.nan)


def process_volume(path, target_height, cell, cache, *, include_observation_mask=False):
    with IrisRawFile(path, loaddata=False) as radar:
        site = radar.site_coords
        if site not in cache:
            cache[site] = target_geometry(cell, site)
        axis, lon, lat, az, arc = cache[site]
        config = radar.ingest_header["task_configuration"]["task_range_info"]
        if config["variable_range_bin_spacing_flag"]:
            raise ValueError("variable gate spacing")
        step = config["step_output_bins"] / 100
        first = config["range_first_bin"] / 100 or step / 2
        shape = az.shape
        result = np.full(shape, np.nan, dtype="float32")
        covered = np.zeros(shape, dtype=bool)
        observed = np.zeros(shape, dtype=bool) if include_observation_mask else None
        previous = None
        times, angles = [], []
        for index in sorted(radar.data):
            sweep = radar.data[index]
            hdr = sweep["ingest_data_hdrs"][MOMENT]
            angles.append(round(float(hdr["fixed_angle"]), 2))
            radar.get_moment(index, MOMENT)
            data = sweep["sweep_data"]
            valid_rays = data["rbins"] > 0
            if not valid_rays.any():
                previous = None
                continue
            offsets = data["dtime"][valid_rays]
            times.extend(hdr["sweep_start_time"] + timedelta(seconds=int(s)) for s in (offsets.min(), offsets.max()))
            h, v = sample_sweep(data, az, arc, site[2], first, step)
            if observed is not None:
                observed |= np.isfinite(h)
            if previous is not None:
                lower, low_v = previous
                bracket = (lower <= target_height) & (target_height <= h) & (h > lower)
                covered |= bracket
                use = bracket & np.isfinite(low_v) & np.isfinite(v)
                w = (target_height - lower[use]) / (h[use] - lower[use])
                z = (1 - w) * 10 ** (low_v[use] / 10) + w * 10 ** (v[use] / 10)
                result[use] = 10 * np.log10(z)
            previous = h, v
        if len(angles) < 2 or not times or any(a >= b for a,b in zip(angles, angles[1:])):
            raise ValueError(f"incomplete or unordered volume: {angles}")
        volume = (result, covered, min(times), max(times), site, angles)
        return (*volume, observed) if include_observation_mask else volume


def load_rows(inventory, day, task):
    """Select successful volumes of one day and scan task from an inventory CSV."""
    with Path(inventory).open(encoding="utf-8-sig") as stream:
        return [r for r in csv.DictReader(stream) if r["name_time"].startswith(day + "T")
                and r["task"] == task and r["status"] == "ok"]


def build_day(rows, height, cell, raw, folder):
    """Process every volume in rows into one daily NetCDF. Returns a stats dict.

    Raises LookupError when no volume could be processed. Failures of individual
    volumes are recorded in volumes.csv and never abort the whole day.
    """
    tasks = {row["task"] for row in rows}
    if len(tasks) != 1:
        raise ValueError(f"Expected rows from exactly one scan task, found {sorted(tasks)}")
    task = next(iter(tasks))
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    arrays, masks, starts, ends, names, log = [], [], [], [], [], []
    observations = []
    cache = {}
    for i, row in enumerate(rows, 1):
        record = dict(source=row["path"], status="ok", start_utc="", end_utc="",
                      angles_deg="", covered_pixels="", valid_pixels="", max_dbz="")
        try:
            field, cover, start, end, site, angles, observed = process_volume(
                Path(raw) / row["path"], height, cell, cache, include_observation_mask=True)
            peak = float(np.nanmax(field)) if np.isfinite(field).any() else ""
            record.update(start_utc=start.isoformat(), end_utc=end.isoformat(),
                          angles_deg=" ".join(map(str, angles)), covered_pixels=int(cover.sum()),
                          valid_pixels=int(np.isfinite(field).sum()), max_dbz=peak)
            arrays.append(field)
            masks.append(cover.astype("uint8"))
            observations.append(observed.astype("uint8"))
            starts.append(np.datetime64(start.replace(tzinfo=None), "ms"))
            ends.append(np.datetime64(end.replace(tzinfo=None), "ms"))
            names.append(row["path"])
        except Exception as exc:
            record["status"] = f"{type(exc).__name__}: {exc}"
        log.append(record)
        if i == 1 or i % 12 == 0:
            print(f"{i}/{len(rows)} {row['path']} {record['status']}", flush=True)
    save_csv(folder / "volumes.csv", log, log[0].keys())
    if not arrays:
        raise LookupError("No successful volumes. See volumes.csv.")
    axis, lon, lat, _, _ = next(iter(cache.values()))
    ds = xr.Dataset(
        {"DBZH": (("time", "y", "x"), np.stack(arrays),
                  {"units":"dBZ", "long_name":"CAPPI horizontal reflectivity", "grid_mapping":"crs"}),
         "beam_support": (("time","y","x"), np.stack(masks),
                          {"long_name":"1 where adjacent observed sweeps bracket target altitude"}),
         "radar_observation_mask": (("time","y","x"), np.stack(observations),
                                    {"long_name":"1 where at least one sampled ray contains a gate at the target horizontal position"}),
         "radar_valid_mask": (("time","y","x"), np.isfinite(np.stack(arrays)).astype("uint8"),
                              {"long_name":"1 where the CAPPI DBZH is finite"}),
         "scan_end": ("time", ends), "source_file": ("time", names),
         "crs": ((), 0, CRS_GRID.to_cf())},
        coords={"time": ("time", starts, {"long_name":"earliest recorded ray, UTC"}),
                "x": ("x", axis, {"standard_name":"projection_x_coordinate","units":"m"}),
                "y": ("y", axis, {"standard_name":"projection_y_coordinate","units":"m"}),
                "latitude": (("y","x"), lat, {"units":"degrees_north"}),
                "longitude": (("y","x"), lon, {"units":"degrees_east"}),
                "altitude": ((),height, {"units":"m", "positive":"up","long_name":"height above mean sea level"})},
        attrs={"scan_task":task, "source_moment":MOMENT, "xradar_version":xradar.__version__,
               "site_locations_lon_lat_alt_m":str(list(cache)), "grid_cell_m":cell,
               "method":"Nearest ray within 1 degree and nearest range gate per sweep; vertical linear Z between adjacent sweeps, 4/3 Earth. Missing values retained."})
    temp = folder / "cappi.tmp.nc"
    ds.to_netcdf(temp, engine="netcdf4", encoding={
        k: {"zlib": True, "complevel": 3}
        for k in ("DBZH", "beam_support", "radar_observation_mask", "radar_valid_mask")
    })
    temp.replace(folder / "cappi.nc")
    plot_sample(ds, folder)
    print(f"{len(arrays)}/{len(rows)} volumes written to {folder}", flush=True)
    return {"ok": len(arrays), "total": len(rows), "folder": folder,
            "failed": [r["source"] for r in log if r["status"] != "ok"]}


def run(args):
    rows = load_rows(args.out / "inventory.csv", args.day, args.task)
    if not rows:
        raise SystemExit("No matching volumes. Run radar_inventory.py first and check --day.")
    folder = args.out / f"{args.day}_{args.task}_{args.height:g}m_{args.cell:g}m"
    if args.limit:
        rows = rows[:args.limit]
        folder = folder / f"first_{args.limit}"
    stats = build_day(rows, args.height, args.cell, args.raw, folder)
    if stats["ok"] < stats["total"]:
        raise SystemExit("Partial output: inspect volumes.csv.")


def plot_sample(ds, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    counts = np.isfinite(ds.DBZH.values).sum(axis=(1,2))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    half = 128 * ds.attrs["grid_cell_m"] / 1000
    palette = plt.colormaps["turbo"].with_extremes(bad="lightgray")
    for ax, idx in zip(axes, [int(np.argmin(counts)), int(np.argmax(counts))]):
        im = ax.imshow(ds.DBZH.values[idx], origin="lower", extent=[-half,half,-half,half],
                       cmap=palette, vmin=-10, vmax=60)
        ax.plot(0, 0, "k+", markersize=8)
        ax.set(title=str(ds.time.values[idx])[:19].replace("T"," ")+" UTC",
               xlabel="Đông (km)", ylabel="Bắc (km)")
    fig.colorbar(im, ax=axes, label="Độ phản hồi (dBZ)", shrink=.8, extend="both")
    fig.suptitle(f"Radar Nhà Bè · CAPPI {float(ds.altitude):g} m · Màu xám: thiếu giá trị")
    fig.savefig(folder / "preview.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--day", default="2025-08-20")
    parser.add_argument("--task", choices=["CD1","CD2"], default="CD2")
    parser.add_argument("--height", type=float, default=2000)
    parser.add_argument("--cell", type=float, default=1000)
    parser.add_argument("--limit", type=int, help="Only the first N volumes, in a separate folder")
    args = parser.parse_args()
    if not all(np.isfinite(v) and v > 0 for v in (args.height, args.cell)) or (args.limit is not None and args.limit < 1):
        parser.error("height, cell and limit must be positive")
    run(args)
