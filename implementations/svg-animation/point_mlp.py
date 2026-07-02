import math
import torch
import torch.nn as nn
import pydiffvg


# ── Positional Encodings ───────────────────────────────────────────────────────

class NeRFEncoding(nn.Module):
    """
    NeRF-style positional encoding for 2D control point coordinates.
    γ(p) = [sin(2^0 π p), cos(2^0 π p), ..., sin(2^(L-1) π p), cos(2^(L-1) π p)]
    x, y 각각 적용 → output dim = 4 * n_freqs.  LiveSketch의 project_xy(raw xy)를 대체.
    """
    def __init__(self, n_freqs: int = 6, canvas_size: int = 512):
        super().__init__()
        self.canvas_size = canvas_size
        self.out_dim     = 4 * n_freqs
        freqs = 2.0 ** torch.arange(n_freqs).float() * math.pi
        self.register_buffer('freqs', freqs)

    def forward(self, xy: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        """
        xy: (..., 2)  →  (..., 4*n_freqs)
        alpha: annealing progress in [0, n_freqs].
               Coarse-to-fine weight (DT Appendix B):
               w_k = (1 - cos(pi * clamp(alpha-k, 0, 1))) / 2
               alpha >= n_freqs means full activation.
        """
        p = xy / self.canvas_size
        x, y = p[..., 0:1], p[..., 1:2]
        k = torch.arange(len(self.freqs), device=xy.device).float()
        u = (alpha - k).clamp(0.0, 1.0)
        w = 0.5 * (1.0 - torch.cos(math.pi * u))  # (n_freqs,)
        sx = torch.sin(x * self.freqs) * w
        cx = torch.cos(x * self.freqs) * w
        sy = torch.sin(y * self.freqs) * w
        cy = torch.cos(y * self.freqs) * w
        return torch.cat([sx, cx, sy, cy], dim=-1)


class PositionalEncoding(nn.Module):
    """Sinusoidal PE. 시퀀스 위치(frame × point 순서)를 구분."""
    def __init__(self, d_model: int, max_len: int = 10000):
        super().__init__()
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:x.size(0)]


# ── Local MLP ─────────────────────────────────────────────────────────────────

class PointMLP(nn.Module):
    """
    per-point offset 예측.
    frame index를 직접 입력으로 받아 명시적 temporal conditioning.

    입력: base_points (total_points, 2)
    출력: offsets     (T_frames, total_points, 2)
    """
    def __init__(
        self,
        total_points: int,
        num_frames:   int,
        inter_dim:    int = 128,
        n_freqs:      int = 6,
        canvas_size:  int = 512,
        n_paths:      int = 1,
        fixed_paths:  list | None = None,
    ):
        super().__init__()
        self.total_points = total_points
        self.num_frames   = num_frames
        self.scale        = math.sqrt(inter_dim)

        self.nerf_enc  = NeRFEncoding(n_freqs=n_freqs, canvas_size=canvas_size)
        self.proj_nerf = nn.Sequential(
            nn.Linear(self.nerf_enc.out_dim, inter_dim),
            nn.LayerNorm(inter_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(inter_dim, inter_dim),
        )
        self.mlp = nn.Sequential(
            nn.Linear(inter_dim, inter_dim),
            nn.LayerNorm(inter_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(inter_dim, inter_dim),
            nn.LayerNorm(inter_dim),
            nn.LeakyReLU(0.2),
        )
        self.out_layer = nn.Linear(inter_dim, 2)
        nn.init.zeros_(self.out_layer.weight)
        nn.init.zeros_(self.out_layer.bias)
        self.n_paths     = n_paths
        self.fixed_paths = fixed_paths or []
        # per-path per-frame offset: frame 0=0, frame 1~T-1=랜덤 (free paths만)
        # (T, N_paths, 2) — path 내 모든 점에 동일하게 적용 → 원 모양 유지
        self.frame_offsets = nn.Parameter(torch.zeros(num_frames, n_paths, 2))
        for i in range(n_paths):
            if i not in self.fixed_paths:
                nn.init.normal_(self.frame_offsets[1:, i, :], std=1.0)

    def get_point_feats(self, base_points: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        """Returns backbone features (P, D) — for GlobalMLP shared backbone."""
        return self.proj_nerf(self.nerf_enc(base_points, alpha=alpha)) * self.scale

    def forward(
        self,
        base_points: torch.Tensor,
        alpha: float = 1.0,
        point_feats: torch.Tensor | None = None,
        point_counts: list[int] | None = None,
    ) -> torch.Tensor:
        """
        base_points:  (total_points, 2)
        point_counts: 각 path의 점 개수 리스트 — per-path broadcast에 사용
        returns:      (T_frames, total_points, 2)
        """
        if point_feats is None:
            point_feats = self.get_point_feats(base_points, alpha=alpha)  # (P, D)

        # point backbone: per-point detail
        x = self.mlp(point_feats)                          # (P, D)
        pt_out = self.out_layer(x)                         # (P, 2)

        # per-path offset → 각 path의 점들에 broadcast
        if point_counts is not None:
            path_offsets = torch.cat([
                self.frame_offsets[:, i:i+1, :].expand(-1, n, -1)
                for i, n in enumerate(point_counts)
            ], dim=1)  # (T, P, 2)
        else:
            path_offsets = self.frame_offsets[:, 0:1, :].expand(-1, base_points.shape[0], -1)

        return pt_out.unsqueeze(0) + path_offsets


# ── Global MLP ────────────────────────────────────────────────────────────────

class GlobalMLP(nn.Module):
    """
    Dynamic Typography 방식 Global MLP.
    frame index + shared point backbone → per-path full affine transform.

    Shared backbone: mean of per-path point features (from NeRF PE projection)
    gives each path a geometric context, not just frame index.

    출력 7 채널 per path: [tx, ty, rot, scale_x, scale_y, shear_x, shear_y]
    out_layer zero-init → 초기 transform = identity
    """
    def __init__(
        self,
        n_paths:      int,
        num_frames:   int,
        inter_dim:    int = 128,
        point_feat_dim: int = 128,  # from shared PointMLP backbone
    ):
        super().__init__()
        self.n_paths    = n_paths
        self.num_frames = num_frames

        self.frame_pe   = PositionalEncoding(inter_dim, max_len=num_frames + 1)
        self.frame_proj = nn.Linear(1, inter_dim)

        # Shared backbone context: aggregate point features per path → inter_dim
        self.context_proj = nn.Linear(point_feat_dim, inter_dim)

        self.mlp = nn.Sequential(
            nn.Linear(inter_dim * 2, inter_dim),  # frame + context
            nn.LayerNorm(inter_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(inter_dim, inter_dim),
            nn.LayerNorm(inter_dim),
            nn.LeakyReLU(0.2),
        )
        self.out_layer = nn.Linear(inter_dim, 7)
        nn.init.normal_(self.out_layer.weight, std=1e-2)
        nn.init.zeros_(self.out_layer.bias)

    def forward(
        self,
        path_feats: torch.Tensor,   # (N_paths, point_feat_dim) — mean of path point features
    ) -> torch.Tensor:
        """returns: (T_frames, N_paths, 7) — [tx, ty, rot, sx, sy, shear_x, shear_y]"""
        device = path_feats.device
        if self.num_frames > 1:
            t = torch.arange(self.num_frames, device=device).float().unsqueeze(1) / (self.num_frames - 1)
        else:
            t = torch.zeros((1, 1), device=device)
        tf  = self.frame_proj(t)             # (T, D)
        tf  = self.frame_pe(tf)              # (T, D)

        ctx = self.context_proj(path_feats)  # (N, D)

        # Broadcast: (T, 1, D) + (1, N, D) → (T, N, 2D)
        tf_exp  = tf.unsqueeze(1).expand(-1, self.n_paths, -1)   # (T, N, D)
        ctx_exp = ctx.unsqueeze(0).expand(self.num_frames, -1, -1)  # (T, N, D)
        x = torch.cat([tf_exp, ctx_exp], dim=-1)                  # (T, N, 2D)

        x   = self.mlp(x)                    # (T, N, D)
        out = self.out_layer(x)              # (T, N, 7)
        return out


# ── 헬퍼 ──────────────────────────────────────────────────────────────────────

def extract_base_points(base_shapes: list) -> tuple[torch.Tensor, list[int]]:
    """Path 리스트 → (total_points, 2), point_counts 리스트."""
    parts, counts = [], []
    for shape in base_shapes:
        pts = shape.points.detach()
        parts.append(pts)
        counts.append(pts.shape[0])
    return torch.cat(parts, dim=0), counts


def _apply_affine(
    points: torch.Tensor,   # (n_pts, 2)
    tx, ty, theta, sx, sy, shear_x, shear_y,
    lambda_t:  float = 1.0,   # translation scale (pixels)
    lambda_r:  float = 1e-2,  # rotation scale (radians)
    lambda_s:  float = 5e-2,  # scale delta
    lambda_sh: float = 1e-1,  # shear scale
) -> torch.Tensor:
    """
    Dynamic Typography Eq.5 affine:
      M = M_scale_shear @ Rotation(CW)
      M_scale_shear = [[sx, shx*sy], [shy*sx, sy]]

    CW rotation: [[cos, sin], [-sin, cos]]
    """
    tx_s = tx * lambda_t
    ty_s = ty * lambda_t
    th_s = theta * lambda_r
    s_x  = 1.0 + sx    * lambda_s
    s_y  = 1.0 + sy    * lambda_s
    shx  = shear_x * lambda_sh
    shy  = shear_y * lambda_sh

    cos_t = torch.cos(th_s)
    sin_t = torch.sin(th_s)

    # DT Eq.5 exact parameterization
    a11 = s_x * cos_t - (shx * s_y) * sin_t
    a12 = s_x * sin_t + (shx * s_y) * cos_t
    a21 = (shy * s_x) * cos_t - s_y * sin_t
    a22 = (shy * s_x) * sin_t + s_y * cos_t

    # centroid 기준 변환: 원점 기준 rotation/shear은 centroid가 멀수록 위치가 튐
    cx = points[:, 0].mean()
    cy = points[:, 1].mean()
    px = points[:, 0] - cx
    py = points[:, 1] - cy

    x_new = a11 * px + a12 * py + cx + tx_s
    y_new = a21 * px + a22 * py + cy + ty_s
    return torch.stack([x_new, y_new], dim=1)


def apply_global_local(
    base_shapes:       list,
    global_transforms: torch.Tensor,   # (T_frames, N_paths, 7)
    local_offsets:     torch.Tensor,   # (T_frames, total_points, 2)
    point_counts:      list[int],
) -> list[list]:
    """
    global full affine + local per-point offset → 프레임별 Path 리스트.
    frames[t][i] = t번째 프레임의 i번째 Path.
    """
    T = global_transforms.shape[0]
    frames = []
    for t in range(T):
        frame_shapes, cursor = [], 0
        for i, (shape, n_pts) in enumerate(zip(base_shapes, point_counts)):
            tx, ty, rot, sx, sy, shx, shy = (global_transforms[t, i, k] for k in range(7))
            g_points  = _apply_affine(shape.points, tx, ty, rot, sx, sy, shx, shy)
            new_points = g_points + local_offsets[t, cursor:cursor + n_pts]
            frame_shapes.append(pydiffvg.Path(
                num_control_points=shape.num_control_points,
                points=new_points,
                is_closed=shape.is_closed,
            ))
            cursor += n_pts
        frames.append(frame_shapes)
    return frames
