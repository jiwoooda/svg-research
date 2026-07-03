import torch
import pydiffvg
from dataclasses import dataclass, field
from typing import List


@dataclass
class Experiment:
    name: str
    prompt: str
    base_shapes: list
    shape_groups: list
    group_counts: list           # 각 그룹이 담당하는 path 수 (순서대로)
    group_names: list            # 로그 출력용 그룹 이름
    path_to_group: dict = field(default_factory=dict)  # keyframe 모드용: {path_idx: group_name}
    fixed_paths: List[int] = field(default_factory=list)  # gradient 차단할 path index
    mono_groups: List[str] = field(default_factory=list)  # mono loss 적용할 그룹 이름
    # kf_bias: keyframe 초기값 bias. {group_name: (channel_idx, start, end)}
    # channel: 0=tx, 1=ty, 2=rotation, 3=scale
    # 예: {'smoke': (1, 0.0, -5.0)} → smoke ty를 0→-5px linspace로 초기화
    kf_bias: dict = field(default_factory=dict)
    T_frames: int = 16  # ModelScope T2V 학습 스펙 (num_frames=16)
    canvas_size: int = 512
    lr: float = 1e-3
    t_range: tuple = (0.4, 0.98)  # 고노이즈 구간(전역 모션 신호) 포함
    n_iters: int = 5000


# ── 실험 1: 굴뚝 연기 ────────────────────────────────────────────────────────
def make_smoke(device) -> Experiment:
    """
    집 + 굴뚝에서 연기가 피어오르는 장면.
    group 0 (house): 집 몸체(오각형), 굴뚝(사각형)   — 고정 유지 기대
    group 1 (smoke): 연기 원 3개                      — 위로 올라가는 움직임 기대
    """
    base_shapes = [
        # 집 몸체 (index 0) — 오각형: 5-segment cubic bezier (직선은 cp를 1/3, 2/3에 배치)
        # anchors: 지붕꼭짓점(255,290) → 오른벽상단(330,358) → 오른바닥(330,458)
        #          → 왼바닥(180,458) → 왼벽상단(180,358) → (닫힘)
        pydiffvg.Path(
            num_control_points=torch.tensor([2, 2, 2, 2, 2]),
            points=torch.tensor([
                [255.0, 290.0],                    # 지붕 꼭짓점
                [280.0, 313.3], [305.0, 336.7],
                [330.0, 358.0],                    # 오른쪽 벽 상단
                [330.0, 391.3], [330.0, 424.7],
                [330.0, 458.0],                    # 오른쪽 바닥
                [280.0, 458.0], [230.0, 458.0],
                [180.0, 458.0],                    # 왼쪽 바닥
                [180.0, 424.7], [180.0, 391.3],
                [180.0, 358.0],                    # 왼쪽 벽 상단
                [205.0, 335.3], [230.0, 312.7],
            ], dtype=torch.float32, device=device),
            is_closed=True,
        ),
        # 굴뚝 (index 1) — 사각형: 4-segment cubic bezier (직선은 cp를 1/3, 2/3에 배치)
        pydiffvg.Path(
            num_control_points=torch.tensor([2, 2, 2, 2]),
            points=torch.tensor([
                [272.0, 262.0],                    # 상단 왼쪽
                [281.3, 262.0], [290.7, 262.0],
                [300.0, 262.0],                    # 상단 오른쪽
                [300.0, 283.0], [300.0, 304.0],
                [300.0, 325.0],                    # 하단 오른쪽
                [290.7, 325.0], [281.3, 325.0],
                [272.0, 325.0],                    # 하단 왼쪽
                [272.0, 304.0], [272.0, 283.0],
            ], dtype=torch.float32, device=device),
            is_closed=True,
        ),
        # 연기 1 (index 2) — 원 근사: cx=286 cy=238 r=22 k=12.1
        pydiffvg.Path(
            num_control_points=torch.tensor([2, 2, 2, 2]),
            points=torch.tensor([
                [286.0, 216.0],
                [298.1, 216.0], [308.0, 225.9],
                [308.0, 238.0],
                [308.0, 250.1], [298.1, 260.0],
                [286.0, 260.0],
                [273.9, 260.0], [264.0, 250.1],
                [264.0, 238.0],
                [264.0, 225.9], [273.9, 216.0],
            ], dtype=torch.float32, device=device),
            is_closed=True,
        ),
        # 연기 2 (index 3) — 원 근사: cx=286 cy=208 r=17 k=9.4
        pydiffvg.Path(
            num_control_points=torch.tensor([2, 2, 2, 2]),
            points=torch.tensor([
                [286.0, 191.0],
                [295.4, 191.0], [303.0, 198.6],
                [303.0, 208.0],
                [303.0, 217.4], [295.4, 225.0],
                [286.0, 225.0],
                [276.6, 225.0], [269.0, 217.4],
                [269.0, 208.0],
                [269.0, 198.6], [276.6, 191.0],
            ], dtype=torch.float32, device=device),
            is_closed=True,
        ),
        # 연기 3 (index 4) — 원 근사: cx=286 cy=182 r=12 k=6.6
        pydiffvg.Path(
            num_control_points=torch.tensor([2, 2, 2, 2]),
            points=torch.tensor([
                [286.0, 170.0],
                [292.6, 170.0], [298.0, 175.4],
                [298.0, 182.0],
                [298.0, 188.6], [292.6, 194.0],
                [286.0, 194.0],
                [279.4, 194.0], [274.0, 188.6],
                [274.0, 182.0],
                [274.0, 175.4], [279.4, 170.0],
            ], dtype=torch.float32, device=device),
            is_closed=True,
        ),
    ]

    shape_groups = [
        pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([0]),
            fill_color=torch.tensor([0.75, 0.55, 0.38, 1.0], device=device),  # 집 몸체 (벽돌색)
        ),
        pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([1]),
            fill_color=torch.tensor([0.45, 0.32, 0.22, 1.0], device=device),  # 굴뚝
        ),
        pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([2]),
            fill_color=torch.tensor([0.85, 0.85, 0.85, 0.9], device=device),  # 연기 1
        ),
        pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([3]),
            fill_color=torch.tensor([0.85, 0.85, 0.85, 0.8], device=device),  # 연기 2
        ),
        pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([4]),
            fill_color=torch.tensor([0.85, 0.85, 0.85, 0.7], device=device),  # 연기 3
        ),
    ]

    return Experiment(
        name="smoke",
        prompt="smoke rising from a chimney on a house, the house stays still",
        base_shapes=base_shapes,
        shape_groups=shape_groups,
        group_counts=[2, 3],
        group_names=["house", "smoke"],
        path_to_group={0: "house", 1: "house", 2: "smoke", 3: "smoke", 4: "smoke"},
        fixed_paths=[0, 1],
        mono_groups=["smoke"],
        kf_bias={},
    )


# ── 실험 2: 모닥불 ────────────────────────────────────────────────────────────
def make_campfire(device) -> Experiment:
    """
    장작 위에서 불꽃이 타오르는 모닥불 장면.
    group 0 (logs):  납작 타원형 장작 2개   — 고정 유지 기대
    group 1 (flame): 물방울형 불꽃 3개      — 위로 흔들리는 움직임 기대

    불꽃 shape: num_control_points=[2,2,2,2], 4 cubic bezier segment
    anchors: 꼭짓점(위), 오른쪽, 바닥, 왼쪽
    """
    base_shapes = [
        # 장작 1 (index 0) — 납작 타원: cx=242 cy=452 rx=68 ry=17  k_x=37.6 k_y=9.4
        pydiffvg.Path(
            num_control_points=torch.tensor([2, 2, 2, 2]),
            points=torch.tensor([
                [242.0, 435.0],                    # 상단
                [279.6, 435.0], [310.0, 442.6],
                [310.0, 452.0],                    # 오른쪽
                [310.0, 461.4], [279.6, 469.0],
                [242.0, 469.0],                    # 하단
                [204.4, 469.0], [174.0, 461.4],
                [174.0, 452.0],                    # 왼쪽
                [174.0, 442.6], [204.4, 435.0],
            ], dtype=torch.float32, device=device),
            is_closed=True,
        ),
        # 장작 2 (index 1) — 납작 타원: cx=268 cy=446 rx=55 ry=13  k_x=30.4 k_y=7.2
        pydiffvg.Path(
            num_control_points=torch.tensor([2, 2, 2, 2]),
            points=torch.tensor([
                [268.0, 433.0],
                [298.4, 433.0], [323.0, 438.8],
                [323.0, 446.0],
                [323.0, 453.2], [298.4, 459.0],
                [268.0, 459.0],
                [237.6, 459.0], [213.0, 453.2],
                [213.0, 446.0],
                [213.0, 438.8], [237.6, 433.0],
            ], dtype=torch.float32, device=device),
            is_closed=True,
        ),
        # 불꽃 1 (index 2) — 큰 물방울형: 꼭짓점(255,335) 바닥(255,422)
        pydiffvg.Path(
            num_control_points=torch.tensor([2, 2, 2, 2]),
            points=torch.tensor([
                [255.0, 335.0],                    # 꼭짓점 (위)
                [272.0, 335.0], [292.0, 375.0],
                [290.0, 405.0],                    # 오른쪽
                [292.0, 430.0], [272.0, 424.0],
                [255.0, 424.0],                    # 바닥
                [238.0, 424.0], [218.0, 430.0],
                [220.0, 405.0],                    # 왼쪽
                [218.0, 375.0], [238.0, 335.0],
            ], dtype=torch.float32, device=device),
            is_closed=True,
        ),
        # 불꽃 2 (index 3) — 중간 물방울형: 꼭짓점(255,348) 바닥(255,414)
        pydiffvg.Path(
            num_control_points=torch.tensor([2, 2, 2, 2]),
            points=torch.tensor([
                [255.0, 348.0],
                [268.0, 348.0], [282.0, 380.0],
                [280.0, 402.0],
                [282.0, 422.0], [268.0, 416.0],
                [255.0, 416.0],
                [242.0, 416.0], [228.0, 422.0],
                [230.0, 402.0],
                [228.0, 380.0], [242.0, 348.0],
            ], dtype=torch.float32, device=device),
            is_closed=True,
        ),
        # 불꽃 3 (index 4) — 작은 물방울형: 꼭짓점(255,358) 바닥(255,408)
        pydiffvg.Path(
            num_control_points=torch.tensor([2, 2, 2, 2]),
            points=torch.tensor([
                [255.0, 358.0],
                [264.0, 358.0], [274.0, 383.0],
                [272.0, 398.0],
                [274.0, 412.0], [264.0, 408.0],
                [255.0, 408.0],
                [246.0, 408.0], [236.0, 412.0],
                [238.0, 398.0],
                [236.0, 383.0], [246.0, 358.0],
            ], dtype=torch.float32, device=device),
            is_closed=True,
        ),
    ]

    shape_groups = [
        pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([0]),
            fill_color=torch.tensor([0.38, 0.22, 0.10, 1.0], device=device),  # 장작 1
        ),
        pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([1]),
            fill_color=torch.tensor([0.30, 0.17, 0.07, 1.0], device=device),  # 장작 2
        ),
        pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([2]),
            fill_color=torch.tensor([0.95, 0.38, 0.05, 0.95], device=device), # 불꽃 1 (짙은 주황)
        ),
        pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([3]),
            fill_color=torch.tensor([0.98, 0.62, 0.10, 0.88], device=device), # 불꽃 2 (주황)
        ),
        pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([4]),
            fill_color=torch.tensor([1.00, 0.90, 0.30, 0.78], device=device), # 불꽃 3 (노랑)
        ),
    ]

    return Experiment(
        name="campfire",
        prompt="a campfire with flames flickering and rising upward, logs stay on the ground",
        base_shapes=base_shapes,
        shape_groups=shape_groups,
        group_counts=[2, 3],
        group_names=["logs", "flame"],
        path_to_group={0: "logs", 1: "logs", 2: "flame", 3: "flame", 4: "flame"},
        fixed_paths=[0, 1],
        mono_groups=["flame"],
        kf_bias={"flame": (1, 0.0, -3.0)},
    )


# ── 실험 3: 열기구 ────────────────────────────────────────────────────────────
def make_balloon(device) -> Experiment:
    """
    열기구가 하늘로 떠오르고 구름이 옆으로 흘러가는 장면.
    group 0 (basket):  사다리꼴 바구니 1개  — 풍선과 함께 위로
    group 1 (balloon): 세로 타원 풍선 1개   — 위로 올라가는 주 움직임
    group 2 (clouds):  납작 타원 구름 3개   — 좌우로 천천히 흐르는 움직임 기대
    """
    base_shapes = [
        # 바구니 (index 0) — 사다리꼴: 4-segment cubic bezier (직선은 cp를 1/3, 2/3에 배치)
        pydiffvg.Path(
            num_control_points=torch.tensor([2, 2, 2, 2]),
            points=torch.tensor([
                [230.0, 380.0],                    # 상단 왼쪽
                [247.3, 380.0], [264.7, 380.0],
                [282.0, 380.0],                    # 상단 오른쪽
                [285.3, 394.0], [288.7, 408.0],
                [292.0, 422.0],                    # 하단 오른쪽
                [268.0, 422.0], [244.0, 422.0],
                [220.0, 422.0],                    # 하단 왼쪽
                [223.3, 408.0], [226.7, 394.0],
            ], dtype=torch.float32, device=device),
            is_closed=True,
        ),
        # 풍선 (index 1) — 세로 타원: cx=256 cy=262 rx=90 ry=112  k_x=49.7 k_y=61.8
        pydiffvg.Path(
            num_control_points=torch.tensor([2, 2, 2, 2]),
            points=torch.tensor([
                [256.0, 150.0],                    # 상단
                [305.7, 150.0], [346.0, 200.2],
                [346.0, 262.0],                    # 오른쪽
                [346.0, 323.8], [305.7, 374.0],
                [256.0, 374.0],                    # 하단
                [206.3, 374.0], [166.0, 323.8],
                [166.0, 262.0],                    # 왼쪽
                [166.0, 200.2], [206.3, 150.0],
            ], dtype=torch.float32, device=device),
            is_closed=True,
        ),
        # 구름 1 (index 2) — 납작 타원: cx=90 cy=138 rx=55 ry=28  k_x=30.4 k_y=15.5
        pydiffvg.Path(
            num_control_points=torch.tensor([2, 2, 2, 2]),
            points=torch.tensor([
                [ 90.0, 110.0],
                [120.4, 110.0], [145.0, 122.5],
                [145.0, 138.0],
                [145.0, 153.5], [120.4, 166.0],
                [ 90.0, 166.0],
                [ 59.6, 166.0], [ 35.0, 153.5],
                [ 35.0, 138.0],
                [ 35.0, 122.5], [ 59.6, 110.0],
            ], dtype=torch.float32, device=device),
            is_closed=True,
        ),
        # 구름 2 (index 3) — 납작 타원: cx=400 cy=188 rx=44 ry=22  k_x=24.3 k_y=12.1
        pydiffvg.Path(
            num_control_points=torch.tensor([2, 2, 2, 2]),
            points=torch.tensor([
                [400.0, 166.0],
                [424.3, 166.0], [444.0, 175.9],
                [444.0, 188.0],
                [444.0, 200.1], [424.3, 210.0],
                [400.0, 210.0],
                [375.7, 210.0], [356.0, 200.1],
                [356.0, 188.0],
                [356.0, 175.9], [375.7, 166.0],
            ], dtype=torch.float32, device=device),
            is_closed=True,
        ),
        # 구름 3 (index 4) — 납작 타원: cx=140 cy=308 rx=38 ry=20  k_x=21.0 k_y=11.0
        pydiffvg.Path(
            num_control_points=torch.tensor([2, 2, 2, 2]),
            points=torch.tensor([
                [140.0, 288.0],
                [161.0, 288.0], [178.0, 297.0],
                [178.0, 308.0],
                [178.0, 319.0], [161.0, 328.0],
                [140.0, 328.0],
                [119.0, 328.0], [102.0, 319.0],
                [102.0, 308.0],
                [102.0, 297.0], [119.0, 288.0],
            ], dtype=torch.float32, device=device),
            is_closed=True,
        ),
    ]

    shape_groups = [
        pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([0]),
            fill_color=torch.tensor([0.48, 0.30, 0.14, 1.0], device=device),  # 바구니
        ),
        pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([1]),
            fill_color=torch.tensor([0.85, 0.15, 0.15, 1.0], device=device),  # 풍선 (빨강)
        ),
        pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([2]),
            fill_color=torch.tensor([0.95, 0.95, 0.95, 0.85], device=device), # 구름 1
        ),
        pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([3]),
            fill_color=torch.tensor([0.95, 0.95, 0.95, 0.80], device=device), # 구름 2
        ),
        pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([4]),
            fill_color=torch.tensor([0.95, 0.95, 0.95, 0.75], device=device), # 구름 3
        ),
    ]

    return Experiment(
        name="balloon",
        prompt="a red hot air balloon moving from left to right across the sky, slowly drifting rightward",
        base_shapes=base_shapes,
        shape_groups=shape_groups,
        group_counts=[1, 1, 3],
        group_names=["basket", "balloon", "clouds"],
        path_to_group={0: "basket", 1: "balloon", 2: "clouds", 3: "clouds", 4: "clouds"},
        mono_groups=["balloon"],
    )


# ── 레지스트리 ────────────────────────────────────────────────────────────────
EXPERIMENTS = {
    "smoke":     make_smoke,
    "campfire":  make_campfire,
    "balloon":   make_balloon,
}
