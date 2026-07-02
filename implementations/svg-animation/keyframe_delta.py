# CSS Keyframe 방식 delta 모듈 (Hierarchical: group + path)
#
# Gradient flow:
#   keyframe_values      (num_groups, K, 4)  — semantic 단위 움직임
#   path_keyframe_values (N_paths,    K, 4)  — path별 미세 조정
#       → 각각 F.interpolate (differentiable linear interp)
#       → group_delta (num_groups, T_frames, 4)
#       → path_delta  (N_paths,   T_frames, 4)
#       → final_delta = group_delta[group_of_path] + path_delta[path]
#       → (N_paths, T_frames, 4)
#       → apply_delta → DiffVG → pixel_frames → SDS loss → .backward()

import torch
import torch.nn as nn
import torch.nn.functional as F


class KeyframeDelta(nn.Module):
    """
    Hierarchical CSS Keyframe delta:
      final_delta = group_delta + path_delta

    - group_delta: semantic 단위 (smoke 전체가 위로)
    - path_delta:  path별 미세 조정 (smoke1, smoke2 각각 다르게 퍼짐)

    Args:
        group_names  : 그룹 이름 리스트 (예: ['house', 'smoke'])
        N_paths      : 전체 path 수
        n_keyframes  : keyframe 개수 (기본 4)
        T_frames     : 출력 프레임 수 (기본 16)
        device       : torch device
    """

    def __init__(
        self,
        group_names: list,
        N_paths: int,
        n_keyframes: int = 4,
        T_frames: int = 16,
        device='cpu',
    ):
        super().__init__()
        self.group_names = group_names
        self.num_groups  = len(group_names)
        self.N_paths     = N_paths
        self.n_keyframes = n_keyframes
        self.T_frames    = T_frames
        self._group_idx  = {name: i for i, name in enumerate(group_names)}

        # group keyframe: semantic 단위 움직임 (num_groups, K, 4)
        self.keyframe_values = nn.Parameter(
            torch.zeros(self.num_groups, n_keyframes, 4, device=device)
        )

        # path keyframe: 개별 path 미세 조정 (N_paths, K, 4)
        self.path_keyframe_values = nn.Parameter(
            torch.zeros(N_paths, n_keyframes, 4, device=device)
        )

    def _interpolate(self, kf: torch.Tensor) -> torch.Tensor:
        """
        (N, K, 4) → (N, T_frames, 4) via differentiable linear interp
        N은 num_groups 또는 N_paths
        """
        N = kf.shape[0]
        x = kf.permute(0, 2, 1).reshape(N * 4, 1, self.n_keyframes)
        x = F.interpolate(x, size=self.T_frames, mode='linear', align_corners=True)
        return x.reshape(N, 4, self.T_frames).permute(0, 2, 1)

    def get_path_delta(self, path_to_group: dict) -> torch.Tensor:
        """
        final_delta = group_delta[group_of_path] + path_delta[path]

        Args:
            path_to_group: {path_idx: group_name}

        Returns:
            (N_paths, T_frames, 4)
        """
        group_delta = self._interpolate(self.keyframe_values)       # (G, T, 4)
        path_delta  = self._interpolate(self.path_keyframe_values)  # (P, T, 4)

        N_paths = len(path_to_group)
        rows = [
            group_delta[self._group_idx[path_to_group[p]]] + path_delta[p]
            for p in range(N_paths)
        ]
        return torch.stack(rows, dim=0)  # (N_paths, T_frames, 4)
