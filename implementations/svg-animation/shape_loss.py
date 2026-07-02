"""
Transition-only triangle regularization for smooth SVG motion.

흐름:
  1. 각 path마다 Delaunay 삼각분할 (전체 control points 사용)
     → anchor points로 만든 polygon 외부 삼각형 제거 (shapely)
  2. 매 iter마다 transition loss 계산
     → 연속 프레임 간 삼각형 내각 변화 최소화
     → jitter/급격한 뒤틀림 억제
"""
import torch
import torch.nn.functional as F
import numpy as np
from scipy.spatial import Delaunay
from shapely.geometry import Polygon, Point


# ── 1. 삼각분할 전처리 ──────────────────────────────────────────────────────────

def _anchor_indices(num_control_points: torch.Tensor) -> list[int]:
    """cubic bezier path에서 anchor point의 로컬 인덱스 반환."""
    indices, pos = [], 0
    for ncp in num_control_points.tolist():
        indices.append(pos)
        pos += int(ncp) + 1
    return indices


def _build_path_triangles(
    points_np: np.ndarray,
    anchor_idx: list[int],
) -> np.ndarray:
    """
    Delaunay 삼각분할 후 polygon 외부 삼각형 제거.
    반환: (n_triangles, 3) 로컬 index 배열
    """
    anchor_pts = points_np[anchor_idx]
    try:
        poly = Polygon(anchor_pts).buffer(0)
    except Exception:
        poly = None

    tri = Delaunay(points_np)
    faces = tri.simplices  # (n_tri, 3)

    if poly is None or not poly.is_valid:
        return faces

    centroids = points_np[faces].mean(axis=1)
    mask = np.array([poly.contains(Point(c)) for c in centroids])
    return faces[mask]


def build_triangles(
    base_shapes: list,
    point_counts: list[int],
) -> list[tuple[int, int, int]]:
    """
    모든 path에 대해 Delaunay 삼각분할 수행 (전처리, 1회).
    반환: [(global_i, global_j, global_k), ...]
    """
    triangles = []
    cursor = 0
    for shape, n_pts in zip(base_shapes, point_counts):
        pts_np = shape.points.detach().cpu().numpy()
        anchor_idx = _anchor_indices(shape.num_control_points)
        local_faces = _build_path_triangles(pts_np, anchor_idx)
        for face in local_faces:
            triangles.append((cursor + int(face[0]), cursor + int(face[1]), cursor + int(face[2])))
        cursor += n_pts
    return triangles


def make_faces_tensor(
    triangles: list[tuple[int, int, int]],
    device: torch.device,
) -> torch.Tensor:
    """triangles 리스트 → (n_tri, 3) long tensor. 루프 밖에서 1회 호출."""
    return torch.tensor(triangles, dtype=torch.long, device=device)


# ── 2. Transition Loss (Angle Continuity) ─────────────────────────────────────

def _triangle_angles(points: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """
    삼각형 내각 계산.
    points : (P, 2)
    faces  : (n_tri, 3) long tensor
    반환   : (n_tri, 3)
    """
    tri = points[faces]                              # (n_tri, 3, 2)
    roll1 = torch.roll(tri, 1, dims=1)              # 이전 꼭짓점
    roll2 = torch.roll(tri, -1, dims=1)             # 다음 꼭짓점
    e1 = F.normalize(roll1 - tri, dim=-1, eps=1e-6)
    e2 = F.normalize(roll2 - tri, dim=-1, eps=1e-6)
    cosine = (e1 * e2).sum(dim=-1).clamp(-1 + 1e-6, 1 - 1e-6)
    return torch.arccos(cosine)


def transition_loss_all_frames(
    all_points: torch.Tensor,  # (T_frames, total_points, 2) -- global+local 합성 결과
    faces: torch.Tensor,       # (n_tri, 3) long
) -> torch.Tensor:
    """
    연속 프레임 간 내각 보존 loss 평균.
    L_trans = mean_t MSE(angles(frame_{t+1}), angles(frame_t).detach())
    """
    if faces is None or faces.numel() == 0:
        return all_points.new_zeros(())

    T = all_points.shape[0]
    if T < 2:
        return all_points.new_zeros(())

    total = all_points.new_zeros(())
    for t in range(T - 1):
        angles_t = _triangle_angles(all_points[t], faces).detach()
        angles_t1 = _triangle_angles(all_points[t + 1], faces)
        total = total + F.mse_loss(angles_t1, angles_t)
    return total / (T - 1)
