"""Download currents and winds from the PacIOOS ERDDAP server.

    python scripts/fetch_data.py            # everything but radar, 30+ minutes
    python scripts/fetch_data.py map        # one job

Writes data/{sites,train,map}_*.npz. All series share these conventions:
u/v in m/s, axes (time, point), times in hours since the file's `start`.
Requests are cached in data/raw/, which is not committed.

The radar server keeps only about the last 92 days, so the committed
data/radar_2026.npz can no longer be downloaded. Keep it.
"""
import hashlib
import io
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

ERDDAP = "https://pae-paha.pacioos.hawaii.edu/erddap/griddap/"
DATA = Path(__file__).resolve().parent.parent / "data"

# Test sites. Chosen for spread, before looking at any energy result.
SITES = {
    "ALOHA": (22.75, -158.00),  # open ocean; the real ALOHA cabled observatory
    "Kona lee": (19.50, -156.60),  # eddies in the wind shadow of Hawaii island
    "Alenuihaha": (20.35, -156.10),  # channel between Maui and Hawaii
    "South Oahu": (20.90, -158.20),  # south of Pearl Harbor, exposed to the trades
}
TEST = ("2026-01-01T00:00:00Z", "2026-12-20T00:00:00Z")
TEST_2020 = ("2020-01-01T00:00:00Z", "2020-12-20T00:00:00Z")
TRAIN = ("2018-01-01T00:00:00Z", "2019-12-31T00:00:00Z")
# An offshore cell with about 90% radar coverage. Picked for coverage alone.
RADAR_AT = (21.10, -158.12)
RADAR = ("2026-09-23T00:00:00Z", "2026-12-20T00:00:00Z")


def get(query):
    """Fetch one ERDDAP query as netCDF-3, with an on-disk cache."""
    path = DATA / "raw" / (hashlib.sha1(query.encode()).hexdigest() + ".nc")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = ERDDAP + urllib.parse.quote(query, safe="?=,&()")
        for attempt in range(4):
            try:
                body = urllib.request.urlopen(url, timeout=300).read()
                break
            except OSError as e:
                if attempt == 3:
                    raise RuntimeError(f"{url}: {e}") from e
        path.write_bytes(body)
        print("got", query[:110], len(body) // 1024, "kB", flush=True)
    f = netcdf_file(io.BytesIO(path.read_bytes()), mmap=False)
    out = {}
    for k, v in f.variables.items():
        a = np.array(v[:], dtype=float)
        fill = getattr(v, "_FillValue", None)
        if fill is not None:
            a[np.isclose(a, float(np.ravel(fill)[0]))] = np.nan
        out[k] = a * getattr(v, "scale_factor", 1.0)
    return out


def months(span):
    """Split a time span into calendar months to keep requests small."""
    a, b = (np.datetime64(s.rstrip("Z")) for s in span)
    edges = [a]
    m = a.astype("M8[M]") + np.timedelta64(1, "M")
    while m < b:
        edges.append(m.astype("M8[s]")); m += np.timedelta64(1, "M")
    edges.append(b)
    for lo, hi in zip(edges[:-1], edges[1:]):
        yield f"{lo.astype('M8[s]')}Z", f"{(hi - np.timedelta64(1, 's')).astype('M8[s]')}Z"


def series(dataset, names, span, where, depth=False):
    """Two variables over a span; `where` is the lat/lon part of the query."""
    def one(m):
        lev = "[0]" if depth else ""
        sel = f"[({m[0]}):1:({m[1]})]{lev}{where}"
        return get(f"{dataset}.nc?" + ",".join(n + sel for n in names))

    with ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(one, months(span)))
    t = np.concatenate([p["time"] for p in parts])
    u, v = (np.concatenate([p[n].reshape(len(p["time"]), -1) for p in parts]) for n in names)
    # ERDDAP snaps month edges to the nearest sample, which can repeat one.
    t, keep = np.unique(t, return_index=True)
    lat, lon = np.meshgrid(parts[0]["latitude"], parts[0]["longitude"], indexing="ij")
    return t, u[keep], v[keep], lat.ravel(), lon.ravel()


def nearest(lat, lon, lat0, lon0):
    return int(np.argmin((lat - lat0) ** 2 + ((lon - lon0) * np.cos(np.radians(lat0))) ** 2))


def save(name, start, tc, uc, vc, tw, uw, vw, **extra):
    t0 = np.datetime64(start.rstrip("Z")).astype("M8[s]").astype(float)
    np.savez_compressed(DATA / f"{name}.npz", start=start,
                        tc=((tc - t0) / 3600).astype("f4"), uc=uc.astype("f4"), vc=vc.astype("f4"),
                        tw=((tw - t0) / 3600).astype("f4"), uw=uw.astype("f4"), vw=vw.astype("f4"), **extra)
    print("saved", name, uc.shape, uw.shape, f"missing current {np.isnan(uc).mean():.2%}, wind {np.isnan(uw).mean():.2%}")


def fetch_sites(name, dataset, span):
    cur, win = [], []
    for lat, lon in SITES.values():
        at = f"[({lat})][({lon})]"
        cur.append(series(dataset, ("u", "v"), span, at, depth=True))
        win.append(series("wrf_hi", ("Uwind", "Vwind"), span, at))
    col = lambda rows, i: np.concatenate([r[i] for r in rows], 1)
    save(name, span[0], cur[0][0], col(cur, 1), col(cur, 2),
         win[0][0], col(win, 1), col(win, 2), names=list(SITES),
         lat=[r[3][0] for r in cur], lon=[r[4][0] for r in cur])


def fetch_grid(name, dataset, span, stride):
    """A coarse grid of ocean points, with the nearest wind cell for each."""
    t, u, v, lat, lon = series(dataset, ("u", "v"), span,
                               f"[8:{stride}:186][8:{stride}:286]", depth=True)
    sea = np.isfinite(u).all(0) & np.isfinite(v).all(0)
    tw, uw, vw, wlat, wlon = series("wrf_hi", ("Uwind", "Vwind"), span, "[2:6:135][2:6:210]")
    near = [nearest(wlat, wlon, a, o) for a, o in zip(lat[sea], lon[sea])]
    save(name, span[0], t, u[:, sea], v[:, sea], tw, uw[:, near], vw[:, near],
         lat=lat[sea], lon=lon[sea])


def fetch_radar():
    """Measured surface currents, and the model at the same place and dates."""
    at = "[({})][({})]".format(*RADAR_AT)
    tw, uw, vw, _, _ = series("wrf_hi", ("Uwind", "Vwind"), RADAR, at)
    t, u, v, lat, lon = series("hfradar_ushi_6km", ("u", "v"), RADAR, at)
    save("radar_2026", RADAR[0], t, u, v, tw, uw, vw, lat=lat, lon=lon)
    t, u, v, lat, lon = series("roms_hiig", ("u", "v"), RADAR, at, depth=True)
    save("model_at_radar", RADAR[0], t, u, v, tw, uw, vw, lat=lat, lon=lon)


if __name__ == "__main__":
    jobs = {
        "sites": lambda: fetch_sites("sites_2026", "roms_hiig", TEST),
        # Same places in the reanalysis, to separate "which year" from "which model".
        "sites2020": lambda: fetch_sites("sites_2020", "roms_hiig_reanalysis", TEST_2020),
        "radar": fetch_radar,
        "train": lambda: fetch_grid("train_2018_2019", "roms_hiig_reanalysis", TRAIN, 28),
        "map": lambda: fetch_grid("map_2026", "roms_hiig", TEST, 14),
    }
    for job in sys.argv[1:] or [j for j in jobs if j != "radar"]:
        jobs[job]()
