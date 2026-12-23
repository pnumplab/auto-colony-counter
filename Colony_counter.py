import base64
import csv
import io
import json
import math
from datetime import datetime
from heapq import heapify, heappop, heappush
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

# 단계별 결과 캐시 크기입니다. 한 번에 올리는 10장을 기억합니다.
# 인터넷에 올린 앱은 메모리가 작으므로 넉넉하게 잡지 않습니다.
CACHE_ENTRIES = 10

POLARITIES = {"배지보다 밝음": "bright", "배지보다 어두움": "dark"}

# 효모 콜로니용 기본 설정입니다. 검은 배경에서 찍은 실제 배지 사진에 맞춰 정했습니다.
# 사이드바의 "기본값으로 되돌리기"가 이 값으로 돌려놓습니다.
DEFAULTS = {
    "polarity": "배지보다 밝음",
    "min_diameter_mm": 0.5,
    "brightness_percent": 35,
    "split_depth": 15,
    "min_circularity": 0.35,
    "tntc_limit": 300,
    "remove_marker": False,
    "edge_crop": 0.87,
    "x_offset": 0,
    "y_offset": 0,
}

# 콜로니 크기를 mm로 환산할 때 쓰는 접시 바깥지름입니다.
DISH_MM = 90

# 배지가 거의 흰색으로 찍혀도 이보다 작은 밝기 차이는 콜로니로 보지 않습니다.
MIN_CONTRAST = 8

# 평균과 중앙값으로 구한 배경이 이만큼(밝기 단계) 어긋나는 면적이 넓으면 결과를 믿기 어렵다고 알립니다.
UNEVEN_LEVEL = 6

# 배지 색으로 접시를 찾았을 때, 배지 지름이 접시 지름에서 차지하는 비율입니다.
AGAR_TO_DISH = 0.93

# 배지 밝기의 "검음" 비율보다 어두운 자리가 아래 폭(mm)보다 넓으면 배지가 없는 자리로 봅니다.
# 그 자리와 이어진, "어두움" 비율보다 어두운 부분과 둘레의 여유(mm)까지 함께 뺍니다.
MISSING_AGAR_BLACKNESS = 0.60
MISSING_AGAR_DARKNESS = 0.75
MISSING_AGAR_WIDTH_MM = 5
MISSING_AGAR_MARGIN_MM = 2

# 배지 가장자리는 띠처럼 빛나 보입니다. 분석 영역 경계에서 접시 지름의 아래 비율 안쪽까지만 걸친 후보가
# 가장 긴 쪽을 지름으로 한 원의 "채움" 비율도 못 채울 만큼 길쭉하면 반사 띠로 보고 지웁니다.
RIM_BAND_ZONE = 0.07
RIM_BAND_FILL = 0.30

# 경계에 더 가까운 이 비율 안쪽에서는 원형도가 아래 값보다 낮은 검출을 세지 않습니다.
RIM_ZONE = 0.035
RIM_MIN_CIRCULARITY = 0.55

# 붙은 콜로니 사이의 어두운 경계선을 찾는 설정입니다. 이 폭(mm)보다 좁은 골을 경계선으로 보고,
# 주변 콜로니 밝기보다 "깊이" 비율만큼 어두우면 가장 뚜렷한 경계선으로 칩니다.
# 가장 뚜렷한 경계선에도 "바닥" 가중치는 남겨 윤곽 정보가 사라지지 않게 합니다.
SPLIT_SEAM_MM = 1.0
SPLIT_SEAM_DIP = 0.20
SPLIT_SEAM_FLOOR = 0.3

# 나눈 뒤에도 원형도가 이보다 낮은 울퉁불퉁한 조각은 한 번 더 나눕니다. 그때는 아래의 더 얕은 골(높이 비율과 px)과
# 더 희미한 경계선까지 인정합니다. 직접 센 좌표와 대조해 정한 값입니다.
LUMPY_CIRCULARITY = 0.80
LUMPY_DEPTH = 0.05
LUMPY_MIN_DROP = 0.85
LUMPY_SEAM_DIP = 0.07

# 이렇게 과감하게 나눌 때는 조각이 더 둥글어야 인정합니다. 반사와 얼룩이 잘게 쪼개져 세어지는 것을 막습니다.
LUMPY_MIN_ROUNDNESS = 0.68

# 가장 두꺼운 곳이 이 픽셀 수보다 얇은 덩어리는 과감하게 나누지 않습니다.
LUMPY_MIN_THICKNESS = 8

# 경계선 폭의 이 비율보다 작은 밝은 점은 콜로니 표면의 반사광으로 보고 무시합니다.
SPLIT_HIGHLIGHT_RATIO = 0.4

# 나눈 조각들의 원형도(넓이로 가중한 평균)가 이보다 낮으면 콜로니 덩어리가 아니라고 보고 나누지 않습니다.
# 실제 사진에서 얼룩과 반사는 0.52 이하, 콜로니 덩어리는 0.69 이상이었습니다.
SPLIT_MIN_ROUNDNESS = 0.6

# 잔무늬의 세기가 배지에서 흰색까지 거리의 이 비율을 넘는 곳이 분석 영역의 아래 비율보다 넓으면
# 잔 콜로니가 배지를 덮은 것으로 봅니다.
OVERGROWN_ROUGHNESS = 0.12
OVERGROWN_AREA = 0.80

# 센 결과를 클릭해서 고치는 화면입니다. 이 파일이 없으면 "직접 고치기"를 보여 주지 않습니다.
EDITOR_FILE = Path(__file__).with_name("직접세기.html")
EDITOR_HEIGHT = 820

# 결과 사진에서 분석 영역 바깥을 어둡게 보여 주는 정도입니다.
OUTSIDE_BRIGHTNESS = 0.15

st.set_page_config(
    page_title="Auto Colony Counter",
    page_icon="🧫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 색, 글꼴, 모서리는 .streamlit/config.toml의 테마에서 정합니다. 여기서는 제목 크기와 여백만 다룹니다.
st.markdown("""
    <style>
    .block-container {
        padding-top: 2.5rem;
    }
    .main-title {
        font-size: 1.75rem;
        font-weight: 700;
        line-height: 1.3;
        margin-bottom: 0.15rem;
    }
    .sub-title {
        color: #5c6675;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    </style>
""", unsafe_allow_html=True)

for name, value in DEFAULTS.items():
    st.session_state.setdefault(name, value)


def disc(diameter):
    size = max(3, round(diameter) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def fit_dish_outline(gray):
    """배경과 밝기가 뚜렷이 다른 접시의 타원을 구합니다. 못 찾으면 None입니다."""
    height, width = gray.shape
    blurred = cv2.GaussianBlur(gray, (0, 0), max(1.5, min(height, width) * 0.012))
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    best_score, best_ellipse = 0, None
    for polarity in (binary, cv2.bitwise_not(binary)):
        contours, _ = cv2.findContours(
            polarity, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < gray.size * 0.10 or len(contour) < 5:
                continue

            ellipse = cv2.fitEllipse(contour)
            (x, y), (first_axis, second_axis), angle = ellipse
            short_axis, long_axis = sorted((first_axis, second_axis))
            if short_axis < 0.45 * long_axis or long_axis > 1.2 * max(height, width):
                continue

            ellipse_area = math.pi * first_axis * second_axis / 4
            if not 0.78 <= area / ellipse_area <= 1.16:
                continue

            outline = np.zeros_like(gray)
            cv2.ellipse(outline, ellipse, 255, -1)
            filled = np.zeros_like(gray)
            cv2.drawContours(filled, [contour], -1, 255, -1)

            intersection = cv2.countNonZero(cv2.bitwise_and(outline, filled))
            union = cv2.countNonZero(cv2.bitwise_or(outline, filled))
            fit = intersection / union
            score = fit * area

            if fit >= 0.86 and score > best_score:
                best_score = score
                best_ellipse = ((x, y), (first_axis, second_axis), angle)

    return best_ellipse


def fit_agar_region(bgr):
    """배경이 검지 않은 사진용입니다. 사진 가운데의 배지와 색이 비슷한 영역으로 접시 타원을 구합니다."""
    height, width = bgr.shape[:2]
    step = max(1, min(height, width) // 300)
    small = cv2.GaussianBlur(bgr, (0, 0), step)[::step, ::step]
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    # 밝기는 그늘 때문에 배지 안에서도 변하므로 색보다 덜 봅니다.
    lab[:, :, 0] *= 0.5

    rows, cols = lab.shape[:2]
    ys, xs = np.mgrid[:rows, :cols]
    center = np.hypot(xs - cols / 2, ys - rows / 2) < 0.22 * min(rows, cols)

    # 가운데에서 가장 흔한 밝기를 배지로 봅니다. 가운데에 큰 콜로니가 있어도 배지 쪽이 더 고릅니다.
    level, spread = densest_cluster(lab[:, :, 0][center])
    seed = center & (np.abs(lab[:, :, 0] - level) <= max(3.0, 2 * spread))
    distance = np.linalg.norm(lab - np.median(lab[seed], axis=0), axis=2)
    tolerance = max(10.0, 4 * float(np.median(distance[seed])))
    window = ((min(rows, cols) // 8) | 1,) * 2

    # 찾은 영역 주변의 색과 다시 비교하기를 되풀이해, 완만하게 변하는 배지 끝까지 넓힙니다.
    for attempt in range(4):
        similar = cv2.morphologyEx(
            (distance < tolerance).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8),
        )
        count, labels = cv2.connectedComponents(similar, connectivity=4)
        overlap = np.bincount(labels[center], minlength=count)[1:]
        if len(overlap) == 0 or overlap.max() == 0:
            return None

        agar = (labels == np.argmax(overlap) + 1).astype(np.float32)
        if attempt < 3:
            support = cv2.blur(agar, window)
            nearby = cv2.blur(lab * agar[:, :, None], window) / np.maximum(support, 0.001)[:, :, None]
            distance = np.linalg.norm(lab - nearby, axis=2)
            distance[support < 0.02] = np.inf

    hull = cv2.convexHull(cv2.findNonZero(agar.astype(np.uint8)))
    if len(hull) < 5:
        return None

    filled = np.zeros((rows, cols), dtype=np.uint8)
    cv2.drawContours(filled, [hull], -1, 255, -1)
    touches_border = filled[0].any() or filled[-1].any() or filled[:, 0].any() or filled[:, -1].any()
    if touches_border or cv2.countNonZero(filled) < 0.10 * filled.size:
        return None

    ellipse = cv2.fitEllipse(hull)
    outline = np.zeros_like(filled)
    cv2.ellipse(outline, ellipse, 255, -1)
    fit = cv2.countNonZero(filled & outline) / cv2.countNonZero(filled | outline)
    if fit < 0.90:
        return None

    # 배지는 접시보다 조금 작으므로, 밝기로 찾은 접시 타원과 같은 크기 기준이 되도록 키웁니다.
    (x, y), (first_axis, second_axis), angle = ellipse
    grow = step / AGAR_TO_DISH
    return (x * step, y * step), (first_axis * grow, second_axis * grow), angle


def find_dish(bgr, gray, edge_crop, x_offset, y_offset):
    height, width = gray.shape
    best_ellipse = fit_dish_outline(gray) or fit_agar_region(bgr)
    if best_ellipse is None:
        return np.full_like(gray, 255), min(height, width), False

    (x, y), (first_axis, second_axis), angle = best_ellipse
    dish_mask = np.zeros_like(gray)
    analysis_ellipse = (
        (x + x_offset, y + y_offset),
        (first_axis * edge_crop, second_axis * edge_crop),
        angle,
    )
    cv2.ellipse(dish_mask, analysis_ellipse, 255, -1)
    return dish_mask, min(first_axis, second_axis), True


def find_missing_agar(bgr, dish_mask, dish_diameter):
    """분석 영역 안에서 배지가 없는 넓은 자리를 찾습니다.

    배지를 잘라 냈거나 깨진 자리로, 검은 바닥이나 반사가 비쳐 배지보다 훨씬 어둡습니다.
    """
    inside = dish_mask > 0
    if not np.any(inside):
        return inside

    # 넓은 영역만 찾으므로 줄인 사진으로 충분합니다.
    step = max(1, int(dish_diameter / 300))
    small = bgr[::step, ::step]
    small_inside = inside[::step, ::step]
    if not np.any(small_inside):
        return np.zeros_like(inside)

    # 갈색 반사처럼 한 채널만 어두운 자리도 잡도록 채널마다 따로 봅니다.
    agar_color = np.median(small[small_inside], axis=0)
    dark = (np.any(small < MISSING_AGAR_DARKNESS * agar_color, axis=2) & small_inside).astype(np.uint8)
    black = (np.any(small < MISSING_AGAR_BLACKNESS * agar_color, axis=2) & small_inside).astype(np.uint8)

    # 검은 바닥이 콜로니나 펜 자국보다 넓게 드러난 자리를 찾고, 그 자리와 이어진 어두운 부분을 함께 뺍니다.
    # 그늘진 배지는 이만큼 검지 않으므로 남습니다.
    millimeter = dish_diameter / DISH_MM / step
    wide = cv2.morphologyEx(black, cv2.MORPH_OPEN, disc(MISSING_AGAR_WIDTH_MM * millimeter))
    _, labels = cv2.connectedComponents(dark, connectivity=8)
    connected = np.unique(labels[wide > 0])
    missing = np.isin(labels, connected[connected > 0]).astype(np.uint8)

    # 잘린 모서리는 반짝이므로 여유를 두고 뺍니다.
    missing = cv2.dilate(missing, disc(2 * MISSING_AGAR_MARGIN_MM * millimeter))
    missing = cv2.resize(missing, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    return (missing > 0) & inside


def find_marker_mask(bgr, dish_mask, dish_diameter):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    candidates = (hsv[:, :, 2] <= 55) | (hsv[:, :, 1] >= 110)
    candidates = (candidates & (dish_mask > 0)).astype(np.uint8)
    contours, _ = cv2.findContours(
        candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    mask = np.zeros_like(dish_mask)
    min_stroke_length = max(18, dish_diameter * 0.045)

    for contour in contours:
        _, sides, _ = cv2.minAreaRect(contour)
        width, length = sorted(sides)
        if length < min_stroke_length or width > dish_diameter * 0.15:
            continue

        elongated = length >= 2.8 * max(1, width)
        sparse = width >= 8 and cv2.contourArea(contour) <= 0.32 * width * length
        if elongated or sparse:
            cv2.drawContours(mask, [contour], -1, 255, -1)

    # 검출된 획과 인접한 한 픽셀을 제외합니다.
    mask = cv2.bitwise_and(mask, candidates * 255)
    mask = cv2.dilate(mask, np.ones((3, 3), dtype=np.uint8))
    return cv2.bitwise_and(mask, dish_mask)


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def preprocess_image(file_bytes, edge_crop, x_offset, y_offset, remove_marker, bright_colonies=True):
    if not file_bytes:
        raise ValueError("이미지 파일이 비어 있습니다.")

    data = np.frombuffer(file_bytes, dtype=np.uint8)
    original = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if original is None:
        raise ValueError("이미지를 읽을 수 없습니다. JPG 또는 PNG 파일인지 확인해 주세요.")

    height, width = original.shape[:2]
    if max(height, width) > 1500:
        scale = 1500 / max(height, width)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        original = cv2.resize(original, size, interpolation=cv2.INTER_AREA)

    if original.shape[1] > original.shape[0]:
        original = cv2.rotate(original, cv2.ROTATE_90_CLOCKWISE)

    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    dish_mask, dish_diameter, dish_found = find_dish(original, gray, edge_crop, x_offset, y_offset)

    # 어두운 콜로니를 셀 때는 넓고 어두운 자리가 콜로니일 수 있으므로 그대로 둡니다.
    if dish_found and bright_colonies:
        dish_mask[find_missing_agar(original, dish_mask, dish_diameter)] = 0

    exclusion_mask = np.zeros_like(gray)
    if remove_marker:
        exclusion_mask = find_marker_mask(original, dish_mask, dish_diameter)

    return original, gray, dish_mask, exclusion_mask, dish_diameter, dish_found


def local_background(gray, weights, sigma):
    weighted = cv2.GaussianBlur(gray * weights, (0, 0), sigma)
    support = cv2.GaussianBlur(weights, (0, 0), sigma)
    return np.divide(weighted, support, out=gray.copy(), where=support > 0.001)


def densest_cluster(values):
    """값이 가장 촘촘히 모인 1/4 구간의 중심과, 그 폭에서 추정한 표준편차를 돌려줍니다."""
    if len(values) == 0:
        return 0.0, 0.0

    ordered = np.sort(values[::max(1, len(values) // 200_000)])
    span = max(1, len(ordered) // 4)
    widths = ordered[span:] - ordered[:-span]
    if len(widths) == 0:
        return float(ordered[0]), 0.0

    start = int(np.argmin(widths))
    # 정규분포에서 가운데 25%가 차지하는 폭은 표준편차의 0.637배입니다.
    return float(ordered[start + span // 2]), float(widths[start]) / 0.637


def local_quantile(image, valid, sigma, quantile):
    """주변 밝기의 분위수입니다. 평균과 달리 콜로니가 넓게 덮여도 배경 쪽에 머뭅니다."""
    # 배경은 완만하게 변하므로 띄엄띄엄 뽑은 픽셀로 계산하고 다시 늘립니다.
    step = max(1, int(sigma / 6))
    small = image[::step, ::step]
    weights = valid[::step, ::step].astype(np.float32)
    small_sigma = sigma / step

    bin_width = 4
    bins = (small / bin_width).astype(np.int32)
    target = quantile * cv2.GaussianBlur(weights, (0, 0), small_sigma)
    below = np.zeros_like(small)
    result = np.full_like(small, np.nan)

    # 밝기 구간을 아래에서부터 쌓아 가며 누적 비율이 분위수를 넘는 지점을 찾습니다.
    for index in range(256 // bin_width):
        density = cv2.GaussianBlur(weights * (bins == index), (0, 0), small_sigma)
        crossing = np.isnan(result) & (below + density >= target)
        within = np.divide(target - below, density, out=np.zeros_like(density), where=density > 0)
        result[crossing] = bin_width * (index + within[crossing])
        below += density

    result[np.isnan(result)] = 255
    return cv2.resize(result, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)


def dense_residual(smooth, valid, sigma, min_contrast, sign):
    """콜로니가 넓게 덮인 접시에서 배경과의 차이, 배경 중심값, 노이즈를 다시 구합니다.

    sign은 콜로니가 배지보다 밝으면 1, 어두우면 -1입니다.
    """
    # 콜로니 반대쪽의 낮은 분위수는 콜로니가 대부분을 덮어도 배경 안에 머뭅니다.
    rough = local_quantile(smooth, valid, sigma, 0.15 if sign > 0 else 0.85)
    residual = smooth - rough
    center, spread = densest_cluster(residual[valid & (sign * residual < min_contrast)])

    # 분위수는 한쪽으로 치우치므로, 배경으로 분류된 픽셀만 평균해 배경을 다시 구합니다.
    agar = valid & (np.abs(residual - center) < max(min_contrast, 3.0 * spread))
    weights = agar.astype(np.float32)
    support = cv2.GaussianBlur(weights, (0, 0), sigma)
    weighted = cv2.GaussianBlur(smooth * weights, (0, 0), sigma)
    background = np.divide(weighted, support, out=rough + center, where=support > 0.001)

    residual = smooth - background
    center, spread = densest_cluster(residual[agar])
    return residual, center, spread


def drop_rim_fragments(candidates, dish_mask, dish_diameter):
    """분석 영역 가장자리에만 있는 후보 가운데 접시 테두리나 배지 가장자리의 반사로 보이는 것을 지웁니다."""
    depth = cv2.distanceTransform(dish_mask, cv2.DIST_L2, 3)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, connectivity=8)

    # 경계에 닿은 채 경계 근처에만 머무는 조각입니다.
    touching = np.unique(labels[(depth > 0) & (depth <= 1.5)])
    reaching_inside = np.unique(labels[depth > max(3.0, 0.025 * dish_diameter)])
    fragments = set(np.setdiff1d(touching, reaching_inside).tolist())

    # 가장자리 띠 안에서 길게 늘어진 덩어리는 배지 가장자리가 띠처럼 빛난 것입니다.
    beyond_rim = np.unique(labels[depth > RIM_BAND_ZONE * dish_diameter])
    for label in np.setdiff1d(np.arange(1, len(stats)), beyond_rim):
        x, y, width, height, area = stats[label]
        points = cv2.findNonZero((labels[y:y + height, x:x + width] == label).astype(np.uint8))
        length = max(cv2.minAreaRect(points)[1]) + 1
        if area < RIM_BAND_FILL * math.pi * length ** 2 / 4:
            fragments.add(int(label))

    fragments.discard(0)
    if fragments:
        candidates[np.isin(labels, list(fragments))] = 0
    return candidates


def drop_rim_debris(detections, dish_mask, dish_diameter):
    """가장자리 띠 안에서는 둥근 것만 남깁니다. 반사 조각은 모가 나거나 찌그러져 있습니다."""
    depth = cv2.distanceTransform(dish_mask, cv2.DIST_L2, 3)
    kept = []
    for outline in detections:
        x, y, width, height = cv2.boundingRect(outline)
        in_rim = depth[y:y + height, x:x + width].max() <= RIM_ZONE * dish_diameter
        if not in_rim or circularity(outline) >= RIM_MIN_CIRCULARITY:
            kept.append(outline)
    return kept


def make_candidate_mask(gray, dish_mask, exclusion_mask, dish_diameter, min_contrast, polarity):
    """(콜로니 후보, 배지 밝기가 고르지 않은지, 대비)를 돌려줍니다. polarity는 "bright" 또는 "dark"입니다.

    대비는 배지와의 밝기 차이를 후보 기준으로 나눈 값으로, 1 이상인 곳이 후보입니다.
    """
    valid = (dish_mask > 0) & (exclusion_mask == 0)
    if not np.any(valid):
        return np.zeros_like(gray), False, np.zeros(gray.shape, dtype=np.float32)

    sign = 1.0 if polarity == "bright" else -1.0

    # 배지 바깥과 펜 자국을 제외하고 주변 밝기를 추정합니다.
    weights = valid.astype(np.float32)
    smooth = local_background(gray.astype(np.float32), weights, 0.65)
    sigma = max(5.0, min(60.0, dish_diameter * 0.045))
    background = local_background(smooth, weights, sigma)
    residual = smooth - background

    # 대비가 큰 물체를 빼고 배경을 다시 추정해 검출 주변의 띠를 줄입니다.
    cutoff = max(min_contrast, 3.0 * np.median(np.abs(residual[valid])))
    background_pixels = valid & (np.abs(residual) < cutoff)
    if np.count_nonzero(background_pixels) > np.count_nonzero(valid) / 2:
        background = local_background(smooth, background_pixels.astype(np.float32), sigma)
        residual = smooth - background

    deviations = residual[valid]
    median = np.median(deviations)
    noise = 1.4826 * np.median(np.abs(deviations - median))

    # 콜로니가 접시를 넓게 덮으면 평균으로 구한 배경이 콜로니 쪽으로 끌려가고
    # 기준이 콜로니 대비보다 높아집니다. 주변 중앙값과 크게 어긋나면 배경을 다시 구합니다.
    typical = local_quantile(smooth, valid, sigma, 0.5)
    mismatch = np.abs(background - typical)[valid]
    crowded = bool(np.mean(mismatch > min_contrast / 2) > 0.10)
    if crowded:
        residual, median, noise = dense_residual(smooth, valid, sigma, min_contrast, sign)

    # 막처럼 퍼진 생장, 넓은 반사, 매우 조밀한 콜로니는 접시의 넓은 부분에서 두 배경 추정을 어긋나게 합니다.
    uneven = crowded or bool(np.mean(mismatch > UNEVEN_LEVEL) > 0.10)

    threshold = max(min_contrast, 3.5 * noise)
    strength = (sign * (residual - median) / threshold).astype(np.float32)
    candidates = (valid & (strength >= 1)).astype(np.uint8)
    return drop_rim_fragments(candidates, dish_mask, dish_diameter), uneven, strength


def find_components(mask, min_area):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for label, (x, y, width, height, area) in enumerate(stats[1:], start=1):
        if area < min_area:
            continue
        pixels = (labels[y:y + height, x:x + width] == label).astype(np.uint8)
        yield x, y, area, pixels


def outline_of(pixels, x, y):
    contours, _ = cv2.findContours(
        pixels, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x, y),
    )
    return max(contours, key=cv2.contourArea)


def area_of_diameter(diameter):
    return max(1, math.pi * (diameter / 2) ** 2)


def circularity(outline):
    """원이면 1이고, 길쭉하거나 울퉁불퉁할수록 0에 가까워집니다."""
    perimeter = cv2.arcLength(outline, True)
    return 4 * math.pi * cv2.contourArea(outline) / perimeter ** 2 if perimeter > 0 else 0.0


def is_colony_shaped(pixels, outline, area, min_diameter, min_circularity):
    if area <= 3 and min_diameter <= 2:
        return True

    contour_area = cv2.contourArea(outline)
    if circularity(outline) < min_circularity:
        return False

    hull_area = cv2.contourArea(cv2.convexHull(outline))
    if hull_area == 0 or contour_area / hull_area < 0.50:
        return False

    moments = cv2.moments(pixels, binaryImage=True)
    spread = moments["mu20"] + moments["mu02"]
    difference = math.hypot(moments["mu20"] - moments["mu02"], 2 * moments["mu11"])
    return spread > difference and (spread - difference) / (spread + difference) >= 0.20


def watershed_seeds(distance, min_diameter, min_depth, min_drop=1.0):
    """봉우리마다 씨앗을 하나씩 고릅니다. 더 높은 봉우리와의 사이에 높이의 min_depth 비율이면서
    min_drop(px) 이상인 골이 있어야 따로 셉니다."""
    nearby_max = cv2.dilate(distance, np.ones((5, 5), dtype=np.uint8))
    peaks = (distance == nearby_max) & (distance >= max(1.4, 0.30 * min_diameter))
    _, peak_labels, stats, _ = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
    candidates = []

    for label, (x, y, width, height, _) in enumerate(stats[1:], start=1):
        coordinates = np.argwhere(peak_labels[y:y + height, x:x + width] == label)
        center = coordinates.mean(axis=0)
        dy, dx = coordinates[np.argmin(np.sum((coordinates - center) ** 2, axis=1))]
        px, py = int(x + dx), int(y + dy)
        candidates.append((float(distance[py, px]), px, py))

    separation = max(3.0, 0.60 * min_diameter)
    seed_x = np.empty(len(candidates), dtype=np.intp)
    seed_y = np.empty(len(candidates), dtype=np.intp)
    found = 0

    # floodFill이 채운 자리를 기록합니다. 테두리 한 줄만큼 이미지보다 큽니다.
    reached = np.zeros((distance.shape[0] + 2, distance.shape[1] + 2), dtype=np.uint8)
    fill_flags = 8 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (1 << 8)
    highest = float(distance.max())

    for height, x, y in sorted(candidates, reverse=True):
        xs, ys = seed_x[:found], seed_y[:found]
        if found:
            if np.any(np.hypot(xs - x, ys - y) < separation):
                continue

            # 이 높이에서 다른 봉우리와 이어지면 같은 콜로니로 봅니다.
            saddle_level = max(0.0, height - max(min_drop, min_depth * height))
            # 골 높이와 같은 픽셀은 넘지 않도록 허용 폭을 한 눈금 줄입니다.
            drop = np.nextafter(np.float32(height - saddle_level), np.float32(0))
            _, _, _, (left, top, width, rows) = cv2.floodFill(
                distance, reached, (x, y), 0, float(drop), highest, fill_flags,
            )
            joined = np.any(reached[ys + 1, xs + 1])
            reached[top + 1:top + rows + 1, left + 1:left + width + 1] = 0
            if joined:
                continue

        seed_x[found], seed_y[found] = x, y
        found += 1

    return list(zip(seed_x[:found].tolist(), seed_y[:found].tolist()))


def watershed(surface, markers, mask):
    """씨앗에서 시작해 낮은 곳부터 채웁니다. mask의 바깥 한 줄은 비어 있어야 합니다."""
    width = markers.shape[1]
    levels = surface.ravel().tolist()
    labels = markers.ravel().tolist()
    inside = mask.ravel().tolist()
    neighbors = (-width, -1, 1, width)

    queue = [(levels[i], order, i) for order, i in enumerate(np.flatnonzero(markers).tolist())]
    heapify(queue)
    order = len(queue)

    while queue:
        level, _, i = heappop(queue)
        label = labels[i]
        for step in neighbors:
            j = i + step
            if inside[j] and not labels[j]:
                labels[j] = label
                heappush(queue, (max(level, levels[j]), order, j))
                order += 1

    return np.array(labels, dtype=np.int32).reshape(markers.shape)


def seam_weight(strength, seam_width, deepest_dip):
    """붙은 콜로니 사이의 어두운 경계선에서 작아지는 가중치입니다. 그 밖에서는 1입니다.

    주변 콜로니 밝기보다 deepest_dip 비율만큼 어두우면 가장 뚜렷한 경계선으로 칩니다.
    """
    # 번들거리는 콜로니의 반사광은 작은 밝은 점이라, 두 점 사이가 경계선처럼 보이지 않도록 먼저 깎아 냅니다.
    bright = np.maximum(strength, 0)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, disc(SPLIT_HIGHLIGHT_RATIO * seam_width))

    # 양쪽이 밝은 좁은 골만 메워지므로, 메운 것과의 차이가 경계선의 깊이입니다.
    filled = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, disc(seam_width))
    dip = 1 - np.divide(bright, filled, out=np.ones_like(bright), where=filled > 0)
    return 1 - (1 - SPLIT_SEAM_FLOOR) * np.clip(dip / deepest_dip, 0, 1)


def split_component(
    pixels, weight, min_diameter, min_depth, min_area, min_drop=1.0, min_roundness=None, min_thickness=0.0,
):
    """붙은 덩어리를 나눕니다. (x, y, 픽셀) 목록을 돌려주며 좌표는 pixels 기준입니다.

    나눈 조각이 콜로니답게 둥글지 않거나, 덩어리의 가장 두꺼운 곳이 min_thickness(px)보다 얇으면
    나누지 않고 통째로 돌려줍니다.
    """
    if min_roundness is None:
        min_roundness = SPLIT_MIN_ROUNDNESS
    whole = [(0, 0, pixels)]
    if cv2.countNonZero(pixels) < 2 * min_area:
        return whole

    # 윤곽에서 먼 정도에 경계선 가중치를 곱합니다. 붙은 콜로니 사이는 잘록할 뿐 아니라 어둡기도 해서,
    # 윤곽만으로는 얕던 골이 깊어집니다.
    padded = np.pad(pixels, 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    if 2 * float(distance.max()) < min_thickness:
        return whole
    distance *= np.pad(weight, 1)
    seeds = watershed_seeds(distance, min_diameter, min_depth, min_drop)
    if len(seeds) < 2:
        return whole

    markers = np.zeros_like(padded, dtype=np.int32)
    for label, (x, y) in enumerate(seeds, start=1):
        markers[y, x] = label

    labels = watershed(-distance, markers, mask=padded > 0)[1:-1, 1:-1]
    counts = np.bincount(labels.ravel(), minlength=len(seeds) + 1)[1:]
    valid_labels = np.flatnonzero(counts >= min_area) + 1
    if len(valid_labels) < 2:
        return whole

    # 라벨별로 좌표를 모아 각 조각을 자기 크기만큼만 잘라 냅니다.
    ys, xs = np.nonzero(labels)
    by_label = np.argsort(labels[ys, xs], kind="stable")
    ys, xs = ys[by_label], xs[by_label]
    ends = np.cumsum(counts)

    parts = []
    for label in valid_labels:
        part_y = ys[ends[label - 1] - counts[label - 1]:ends[label - 1]]
        part_x = xs[ends[label - 1] - counts[label - 1]:ends[label - 1]]
        top, bottom = int(part_y[0]), int(part_y[-1]) + 1
        left, right = int(part_x.min()), int(part_x.max()) + 1
        part = (labels[top:bottom, left:right] == label).astype(np.uint8)
        parts.append((left, top, part))

    # 붙은 콜로니를 나누면 조각마다 둥급니다. 조각이 대체로 모났다면 얼룩이나 반사를 쪼갠 것이므로
    # 나누지 않습니다. 얼룩에서는 큰 조각일수록 모나므로 넓이로 가중합니다.
    roundness = np.average(
        [circularity(outline_of(part, 0, 0)) for _, _, part in parts],
        weights=[cv2.countNonZero(part) for _, _, part in parts],
    )
    return parts if roundness >= min_roundness else whole


def find_colonies(mask, strength, min_diameter, min_depth, min_circularity, seam_width):
    """붙은 덩어리는 나누고, 콜로니 모양인 것만 셉니다. (윤곽선 목록, 나눈 덩어리 수)를 돌려줍니다."""
    minimum_area = area_of_diameter(min_diameter)
    weight = seam_weight(strength, seam_width, SPLIT_SEAM_DIP)
    lumpy_weight = seam_weight(strength, seam_width, LUMPY_SEAM_DIP)
    detections = []
    split_count = 0

    for x, y, _, pixels in find_components(mask, minimum_area):
        height, width = pixels.shape
        parts = split_component(
            pixels, weight[y:y + height, x:x + width], min_diameter, min_depth, minimum_area,
        )

        # 혼자 있는 콜로니는 둥급니다. 나누고도 울퉁불퉁한 조각은 아직 여러 개가 붙어 있을 가능성이 높으므로,
        # 그런 조각만 더 얕은 골과 더 희미한 경계선에서도 나눕니다.
        refined = []
        for dx, dy, part in parts:
            if circularity(outline_of(part, 0, 0)) >= LUMPY_CIRCULARITY:
                refined.append((dx, dy, part))
                continue
            rows, columns = part.shape
            top, left = y + dy, x + dx
            pieces = split_component(
                part, lumpy_weight[top:top + rows, left:left + columns], min_diameter,
                min(min_depth, LUMPY_DEPTH), minimum_area, LUMPY_MIN_DROP, LUMPY_MIN_ROUNDNESS,
                # 가는 줄(긁힌 자국, 머리카락)은 픽셀 단위의 울퉁불퉁함만으로도 토막 나므로 이 방식으로 나누지 않습니다.
                min_thickness=max(min_diameter, LUMPY_MIN_THICKNESS),
            )
            refined.extend((dx + px, dy + py, piece) for px, py, piece in pieces)
        split_count += len(refined) > 1

        for dx, dy, part in refined:
            outline = outline_of(part, x + dx, y + dy)
            if is_colony_shaped(part, outline, cv2.countNonZero(part), min_diameter, min_circularity):
                detections.append(outline)

    return detections, split_count


def is_overgrown(signal, analyzed, dish_diameter, headroom):
    """잔 콜로니가 분석 영역을 거의 다 덮었는지 봅니다. 이런 접시는 낱개로 나눠 셀 수 없습니다."""
    if not np.any(analyzed):
        return False

    values = signal.astype(np.float32)
    fine = values - cv2.GaussianBlur(values, (0, 0), dish_diameter * 0.006)
    fine = cv2.GaussianBlur(fine, (0, 0), 0.8)
    window = int(dish_diameter * 0.03) | 1
    roughness = np.sqrt(cv2.blur(fine * fine, (window, window)))
    level = max(0.35 * MIN_CONTRAST, OVERGROWN_ROUGHNESS * headroom)
    return bool(np.mean(roughness[analyzed] > level) > OVERGROWN_AREA)


@st.cache_data(show_spinner=False, max_entries=CACHE_ENTRIES)
def candidate_mask_for(file_bytes, region, brightness_ratio, polarity):
    original, gray, dish, excluded, diameter, _ = preprocess_image(
        file_bytes, *region, polarity == "bright",
    )
    # 효모 콜로니는 크림색이나 분홍색이라 빨강 채널에서 배지와 가장 뚜렷하게 구분됩니다.
    signal = np.ascontiguousarray(original[:, :, 2]) if polarity == "bright" else gray

    # 사진마다 노출이 달라서, 배지 밝기에서 흰색(어두운 콜로니는 검정)까지 거리의
    # 일정 비율을 콜로니 기준으로 삼습니다.
    analyzed = (dish > 0) & (excluded == 0)
    agar_level = float(np.median(signal[analyzed])) if np.any(analyzed) else 0.0
    headroom = 255 - agar_level if polarity == "bright" else agar_level
    min_contrast = max(MIN_CONTRAST, brightness_ratio * headroom)
    mask, uneven, strength = make_candidate_mask(signal, dish, excluded, diameter, min_contrast, polarity)
    return mask, uneven, diameter, is_overgrown(signal, analyzed, diameter, headroom), strength


@st.cache_data(show_spinner=False, max_entries=4 * CACHE_ENTRIES)
def detect_colonies(
    file_bytes, region, brightness_ratio, polarity, min_diameter_mm, min_depth, min_circularity,
):
    """region은 (분석 영역 크기, x 이동, y 이동, 네임펜 제외)입니다.

    (윤곽선 목록, 나눈 덩어리 수, 배지 밝기가 고르지 않은지, 잔 콜로니가 배지를 덮었는지)를 돌려줍니다.
    """
    mask, uneven, dish_diameter, overgrown, strength = candidate_mask_for(
        file_bytes, region, brightness_ratio, polarity,
    )
    # 사진을 가까이서 찍든 멀리서 찍든 같은 크기 기준이 되도록 접시 지름에 맞춰 픽셀로 바꿉니다.
    min_diameter = max(1.0, min_diameter_mm / DISH_MM * dish_diameter)
    detections, split_count = find_colonies(
        mask, strength, min_diameter, min_depth, min_circularity,
        SPLIT_SEAM_MM / DISH_MM * dish_diameter,
    )

    dish = preprocess_image(file_bytes, *region, polarity == "bright")[2]
    return drop_rim_debris(detections, dish, dish_diameter), split_count, uneven, overgrown


def draw_results(original, dish_mask, exclusion_mask, detections, dish_found):
    darkened = (original * OUTSIDE_BRIGHTNESS).astype(np.uint8)
    result = np.where(dish_mask[:, :, None] > 0, original, darkened)

    if dish_found:
        # 배지가 없어 뺀 자리의 둘레도 함께 그립니다.
        border, _ = cv2.findContours(dish_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, border, -1, (255, 110, 30), 1)

    excluded = exclusion_mask > 0
    result[excluded] = result[excluded] * 0.6 + np.array([0, 215, 255]) * 0.4
    cv2.drawContours(result, detections, -1, (0, 255, 0), 2)

    return cv2.cvtColor(original, cv2.COLOR_BGR2RGB), cv2.cvtColor(result, cv2.COLOR_BGR2RGB)


def center_of(outline):
    moments = cv2.moments(outline)
    if moments["m00"] > 0:
        return [round(moments["m10"] / moments["m00"], 1), round(moments["m01"] / moments["m00"], 1)]
    x, y, width, height = cv2.boundingRect(outline)
    return [x + width / 2, y + height / 2]


def editor_page(photos):
    """센 결과를 고치는 화면의 HTML입니다. photos는 (파일 이름, 사진, 윤곽선 목록)의 목록입니다."""
    items = []
    for name, image, detections in photos:
        _, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        items.append({
            "name": name,
            "src": "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii"),
            "points": [center_of(outline) for outline in detections],
        })

    # 파일 이름에 든 글자가 스크립트를 끝내지 못하도록 꺾쇠를 풀어 씁니다.
    payload = json.dumps({"photos": items}, ensure_ascii=False).replace("<", "\\u003c")
    page = EDITOR_FILE.read_text(encoding="utf-8")
    return page.replace("<!-- PRELOAD -->", f"<script>window.PRELOAD = {payload};</script>", 1)


def results_csv(rows):
    """결과표를 엑셀에서 바로 열리는 CSV로 만듭니다. rows는 (파일 이름, 콜로니 수, 참고 목록)의 목록입니다."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(["파일", "콜로니 수", "참고"])
    for name, count, notes in rows:
        # 엑셀은 =, +, -, @로 시작하는 칸을 수식으로 읽으므로 그런 파일 이름 앞에는 작은따옴표를 붙입니다.
        safe_name = "'" + name if name[:1] in "=+-@" else name
        writer.writerow([safe_name, count, " / ".join(note.replace("⚠️ ", "") for note in notes)])

    # 엑셀이 한글을 깨뜨리지 않도록 BOM을 붙입니다.
    return buffer.getvalue().encode("utf-8-sig")


def reset_settings():
    st.session_state.update(DEFAULTS)


def move_region(dx, dy):
    st.session_state.x_offset += dx
    st.session_state.y_offset += dy


def center_region():
    st.session_state.x_offset = 0
    st.session_state.y_offset = 0


st.markdown('<div class="main-title">🧫 Auto Colony Counter</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">효모 콜로니 자동 계수 · MADE BY 치현</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("설정")
    st.radio(
        "콜로니 밝기", list(POLARITIES), key="polarity", horizontal=True,
        help="사진에서 콜로니가 배지보다 밝게 보이는지 어둡게 보이는지 고릅니다.",
    )
    st.slider(
        "최소 콜로니 지름 (mm)", 0.1, 5.0, step=0.1, key="min_diameter_mm",
        help=f"이보다 작은 점은 세지 않습니다. 지름 {DISH_MM}mm 접시를 기준으로 환산합니다.",
    )
    st.slider(
        "콜로니 밝기 기준 (%)", 10, 80, key="brightness_percent",
        help="배지 밝기와 흰색 사이에서 이 비율보다 밝아야 콜로니로 봅니다. "
             "낮추면 흐린 콜로니까지 세고, 높이면 뚜렷한 콜로니만 셉니다.",
    )

    with st.expander("고급 설정"):
        st.slider(
            "붙은 콜로니 분리 (%)", 5, 45, key="split_depth",
            help="낮추면 붙은 콜로니를 더 쉽게 나누고, 높이면 한 덩어리로 더 자주 둡니다.",
        )
        st.slider(
            "최소 원형도", 0.1, 1.0, step=0.05, key="min_circularity",
            help="낮추면 찌그러진 모양도 콜로니로 셉니다.",
        )
        st.number_input(
            "TNTC 기준 (개)", 50, 5000, step=50, key="tntc_limit",
            help="이 개수를 넘으면 TNTC로 표시합니다. 보통 계수 가능 범위는 30–300개입니다.",
        )
        st.checkbox(
            "네임펜 획 제외", key="remove_marker",
            help="어둡거나 채도가 높은 픽셀 중 길게 이어진 획을 골라 제외합니다.",
        )
        st.slider(
            "분석 영역 크기", 0.70, 1.00, step=0.01, key="edge_crop",
            help="찾아낸 배지 테두리에 대한 비율입니다. 결과 사진의 파란 선이 분석 영역입니다.",
        )

        st.caption("분석 영역 위치 (10px씩 이동)")
        _, up, _ = st.columns(3)
        left, middle, right = st.columns(3)
        _, down, _ = st.columns(3)
        up.button("⬆", on_click=move_region, args=(0, -10), width="stretch")
        left.button("⬅", on_click=move_region, args=(-10, 0), width="stretch")
        middle.button("가운데", on_click=center_region, width="stretch")
        right.button("➡", on_click=move_region, args=(10, 0), width="stretch")
        down.button("⬇", on_click=move_region, args=(0, 10), width="stretch")

    st.button("기본값으로 되돌리기", on_click=reset_settings, width="stretch")

settings = st.session_state
region = (settings.edge_crop, settings.x_offset, settings.y_offset, settings.remove_marker)

uploaded_files = st.file_uploader(
    "효모 배지 사진을 올려 주세요 (JPG, PNG · 최대 10장)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)

if uploaded_files:
    if len(uploaded_files) > 10:
        st.warning("처음 10장만 셉니다.")
        uploaded_files = uploaded_files[:10]

    show_original = st.toggle("원본 사진 함께 보기")
    fix_by_hand = EDITOR_FILE.exists() and st.toggle(
        "직접 고치기",
        help="프로그램이 센 자리에 표시를 찍어 놓고, 놓친 콜로니를 클릭해 추가하거나 잘못 센 표시를 지웁니다.",
    )

if uploaded_files and fix_by_hand:
    polarity = POLARITIES[settings.polarity]
    counted = []
    with st.spinner("세는 중..."):
        for uploaded_file in uploaded_files:
            try:
                file_bytes = uploaded_file.getvalue()
                detections = detect_colonies(
                    file_bytes, region, settings.brightness_percent / 100, polarity,
                    settings.min_diameter_mm, settings.split_depth / 100, settings.min_circularity,
                )[0]
                original = preprocess_image(file_bytes, *region, polarity == "bright")[0]
            except (ValueError, cv2.error) as error:
                st.error(f"{uploaded_file.name}: {error}")
                continue
            counted.append((uploaded_file.name, original, detections))

    if counted:
        st.caption("설정을 바꾸거나 이 화면을 껐다 켜도 고친 내용은 남습니다. 고친 사진은 프로그램 결과로 덮어쓰지 않습니다.")
        st.iframe(editor_page(counted), height=EDITOR_HEIGHT)
elif uploaded_files:
    legend = "초록 = 센 콜로니 · 파랑 = 분석 영역 (배지가 없는 자리는 뺌)"
    st.caption(legend + " · 노랑 = 제외한 펜 자국" if settings.remove_marker else legend)
    # 저장 버튼은 사진보다 위에 두되, 내용은 아래에서 다 센 뒤에 채웁니다.
    save_slot = st.empty()
    table_rows = []
    columns = st.columns(3)

    for index, uploaded_file in enumerate(uploaded_files):
        with columns[index % 3]:
            with st.spinner(f"{uploaded_file.name} 분석 중..."):
                try:
                    file_bytes = uploaded_file.getvalue()
                    polarity = POLARITIES[settings.polarity]
                    detections, split_count, uneven, overgrown = detect_colonies(
                        file_bytes, region, settings.brightness_percent / 100, polarity,
                        settings.min_diameter_mm, settings.split_depth / 100, settings.min_circularity,
                    )
                    original, _, dish, excluded, _, dish_found = preprocess_image(
                        file_bytes, *region, polarity == "bright",
                    )
                except (ValueError, cv2.error) as error:
                    st.error(f"{uploaded_file.name}: {error}")
                    table_rows.append((uploaded_file.name, "", [f"세지 못함 · {error}"]))
                    continue

                original_rgb, result_rgb = draw_results(
                    original, dish, excluded, detections, dish_found,
                )

            # 카드마다 숫자, 사진, 참고 사항 순서로 같은 자리에 보여 줍니다.
            count = "TNTC" if overgrown else len(detections)
            st.metric(uploaded_file.name, count if overgrown else f"{count}개")
            st.image(result_rgb, width="stretch")
            if show_original:
                st.image(original_rgb, caption="원본", width="stretch")

            notes = []
            if overgrown:
                notes.append("⚠️ TNTC · 잔 콜로니가 배지를 덮어 낱개로 셀 수 없음")
            elif len(detections) > settings.tntc_limit:
                notes.append(f"⚠️ TNTC · {settings.tntc_limit}개 초과")
            if uneven and not overgrown:
                notes.append(
                    "⚠️ 배지 밝기가 고르지 않음 · 콜로니가 막처럼 퍼졌거나 매우 조밀하거나 "
                    "반사가 넓으면 카운트를 믿기 어려움"
                )
            if dish_found and not np.any(dish):
                notes.append("⚠️ 분석 영역이 사진 밖에 있음 · 고급 설정에서 가운데로 돌려 주세요")
            if not dish_found:
                notes.append("배지 테두리를 찾지 못해 사진 전체를 셌음")
            if split_count:
                notes.append(f"붙은 덩어리 {split_count}곳을 나눠 셌음")
            if not detections and not overgrown:
                notes.append("콜로니를 찾지 못함 · 사진에 콜로니가 보이면 콜로니 밝기 설정을 확인해 주세요")

            for note in notes:
                st.caption(note)
            st.divider()
            table_rows.append((uploaded_file.name, count, notes))

    save_slot.download_button(
        "결과표 저장",
        results_csv(table_rows),
        file_name=f"콜로니_카운트_{datetime.now():%Y%m%d_%H%M}.csv",
        mime="text/csv",
        on_click="ignore",
        help="파일 이름, 콜로니 수, 참고 사항을 엑셀에서 열리는 표로 저장합니다.",
    )
else:
    st.info("배지 사진을 올리면 바로 셉니다. 설정은 왼쪽에서 바꿀 수 있습니다.")
