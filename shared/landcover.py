"""
토지피복 비율 계산 함수 (담당: B, D도 지도 격자에 그대로 재사용)
- ESA WorldCover 10m 지도(GeoTIFF, 위경도 좌표계)에서
  한 지점 주변 반경 r(m) 원 안의 녹지·불투수면·수공간 비율을 계산

WorldCover 클래스 코드:
  10 나무, 20 관목, 30 초지, 40 농경지, 50 건물(시가지), 60 나지,
  80 영구 수역, 90 습지  (그 외 70, 95, 100은 서울에 거의 없음)
"""
import numpy as np
import rasterio
from rasterio.windows import from_bounds

GREEN = [10, 20, 30, 40, 90]
BUILT = [50]
WATER = [80]


def landcover_ratio(src, lat, lon, radius_m=300):
    """
    src : rasterio.open(...)으로 연 WorldCover 지도
    반환: {"green": 0.3, "impervious": 0.6, "water": 0.1}
    """
    dlat = radius_m / 111_320
    dlon = radius_m / (111_320 * np.cos(np.radians(lat)))
    win = from_bounds(lon - dlon, lat - dlat, lon + dlon, lat + dlat, src.transform)
    arr = src.read(1, window=win, boundless=True, fill_value=0)
    if arr.size == 0:
        return {"green": np.nan, "impervious": np.nan, "water": np.nan}

    # 정사각형 창 안에서 '원' 안쪽 픽셀만 남기기
    t = src.window_transform(win)
    rows, cols = np.indices(arr.shape)
    px_lon = t.c + (cols + 0.5) * t.a
    px_lat = t.f + (rows + 0.5) * t.e
    dist = np.sqrt(((px_lat - lat) * 111_320) ** 2 +
                   ((px_lon - lon) * 111_320 * np.cos(np.radians(lat))) ** 2)
    vals = arr[(dist <= radius_m) & (arr > 0)]
    if vals.size == 0:
        return {"green": np.nan, "impervious": np.nan, "water": np.nan}
    return {
        "green": float(np.isin(vals, GREEN).mean()),
        "impervious": float(np.isin(vals, BUILT).mean()),
        "water": float(np.isin(vals, WATER).mean()),
    }


def add_landcover_columns(df, tif_path, radius_m=300):
    """df(lat, lon 열 필요)에 green_300, impervious_300, water_300 열을 추가해서 반환"""
    out = df.copy()
    with rasterio.open(tif_path) as src:
        res = [landcover_ratio(src, la, lo, radius_m) for la, lo in zip(out["lat"], out["lon"])]
    for k in ["green", "impervious", "water"]:
        out[f"{k}_{radius_m}"] = [r[k] for r in res]
    return out



# ── 한강까지 거리 (담당: B, 02_features_B_v2와 똑같은 방법) ──
def make_dist_han(tif_path, bounds=(126.70, 37.38, 127.25, 37.74)):
    """
    WorldCover 물(80) 영역에서 한강 본류를 잡고, 거리 계산 함수를 만들어 돌려줌
    1) 다리로 끊긴 강 잇기 (binary_closing 6번)
    2) 폭 약 100 m 미만 물길(지천·개천) 지우기 (binary_opening 5번)
    3) 남은 물 덩어리 중 가장 큰 것 = 한강 본류
    사용 예: dist_han = make_dist_han(tif); df['dist_han_m'] = dist_han(df['lat'], df['lon'])
    """
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from rasterio.windows import from_bounds
    M = 111_320
    COS = np.cos(np.radians(37.55))
    with rasterio.open(tif_path) as src:
        win = from_bounds(*bounds, src.transform)
        arr = src.read(1, window=win)
        t = src.window_transform(win)
    water = ndimage.binary_closing(arr == 80, structure=np.ones((3, 3)), iterations=6)
    wide = ndimage.binary_opening(water, structure=np.ones((3, 3)), iterations=5)
    lab, n = ndimage.label(wide)
    sizes = ndimage.sum(wide, lab, range(1, n + 1))
    han = lab == (np.argmax(sizes) + 1)
    r, k = np.nonzero(han)
    tree = cKDTree(np.c_[(t.c + (k + 0.5) * t.a) * M * COS, (t.f + (r + 0.5) * t.e) * M])

    def dist_han(lats, lons):
        d, _ = tree.query(np.c_[np.asarray(lons, dtype=float) * M * COS, np.asarray(lats, dtype=float) * M])
        return np.round(d, 0)
    return dist_han


def add_han_distance(df, tif_path):
    """df(lat, lon 열 필요)에 dist_han_m 열을 추가해서 반환 (add_landcover_columns와 같은 쓰임새)"""
    out = df.copy()
    out['dist_han_m'] = make_dist_han(tif_path)(out['lat'], out['lon'])
    return out
