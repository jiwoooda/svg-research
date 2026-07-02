# ============================================================
# 이 파일이 확인하는 것 (핵심):
#
# delta (nn.Parameter)
#   ↓ apply_delta
# 프레임별 도형
#   ↓ DiffVG 렌더링
# 픽셀 tensor
#   ↓ .sum() → total_loss   ← 임의의 숫자 (loss 값은 의미없음)
#   ↓ .backward()           ← gradient를 거꾸로 흘려보냄
# delta.grad                ← 여기에 값이 있으면 연결 성공
#                              None이면 어딘가 연결 끊긴 것
#
# 목적: loss 값이 맞냐 틀리냐가 아니라
#       delta → DiffVG → 픽셀 연결고리가 살아있는지 확인
#       이게 통과되면 다음 단계에서 SDS loss로 교체
# ============================================================
import torch
import torch.nn as nn
import pydiffvg

import sys
sys.path.insert(0, '/mnt/8TB_1/JIU/projects/svg_smoke')
from delta_applicator import apply_delta


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    W, H = 256, 256

    # ── delta 선언 ────────────────────────────────────────────
    # (N_paths=1, T_frames=4, 4=[tx,ty,rotate,scale])
    # nn.Parameter = optimizer가 업데이트할 수 있는 학습 가능한 변수
    # 처음엔 전부 0으로 초기화
    delta = nn.Parameter(torch.zeros(1, 4, 4, device=device))

    # scale 채널(index=3)을 1.0으로 설정
    # scale=0이면 radius=0이 돼서 도형이 사라지기 때문
    # torch.no_grad(): 이 초기화 연산은 gradient 추적 안 함
    with torch.no_grad():
        delta[0, :, 3] = 1.0

    # ── 테스트용 원 생성 ──────────────────────────────────────
    # 실제론 SVG 파일에서 파싱해서 가져옴
    # center=(128,128): 이미지 정중앙, radius=40
    circle = pydiffvg.Circle(
        radius=torch.tensor(40.0, device=device),
        center=torch.tensor([128.0, 128.0], device=device),
    )
    svg_paths = [circle]

    # ── apply_delta 호출 ──────────────────────────────────────
    # delta 값을 원에 적용해서 프레임별 도형 객체 리스트 생성
    # frames[t][i] = t번째 프레임의 i번째 도형
    frames = apply_delta(svg_paths, delta)

    # ── 프레임별 렌더링 + loss 누적 ───────────────────────────
    total_loss = torch.tensor(0.0, device=device)

    for t, frame_shapes in enumerate(frames):
        shapes = frame_shapes # t번째 프레임의 도형 리스트

        # ShapeGroup: 도형에 색상 등 속성 부여
        # fill_color=[1,1,1,1] = 흰색 불투명
        shape_groups = [
            pydiffvg.ShapeGroup(
                shape_ids=torch.tensor([0]),
                fill_color=torch.tensor([1.0, 1.0, 1.0, 1.0], device=device),
            )
        ]

        # DiffVG가 렌더링하기 위한 scene 정보 직렬화
        # W, H, shapes, shape_groups → DiffVG 내부 형식으로 변환
        scene_args = pydiffvg.RenderFunction.serialize_scene(
            W, H, shapes, shape_groups
        )

        # DiffVG 렌더링 실행
        # W, H: 이미지 크기
        # 2, 2: anti-aliasing 샘플 수
        # t: 난수 시드 (프레임마다 다르게)
        # None: 배경 이미지 없음
        # *scene_args: 위에서 직렬화한 scene 정보
        # 출력: (H, W, 4) tensor — RGBA 픽셀값
        render = pydiffvg.RenderFunction.apply
        img = render(W, H, 2, 2, t, None, *scene_args)  # (H, W, 4)
        # 모든 픽셀값 합산해서 loss에 누적
        # 지금은 의미있는 loss가 아니라 gradient 흐름 확인용
        # 실제론 여기에 SDS loss가 들어감
        total_loss = total_loss + img.sum()

    # ── backward ──────────────────────────────────────────────
    # total_loss → img → DiffVG 렌더링 → apply_delta → delta
    # 이 연결고리를 거꾸로 따라가면서 delta.grad 계산
    total_loss.backward()

    # ── gradient 확인 ─────────────────────────────────────────
    print(f"total_loss : {total_loss.item():.4f}")
    print(f"delta.grad : {delta.grad}")

    # delta.grad가 None이면 어딘가에서 gradient 연결이 끊긴 것
    # None이 아니면 delta → DiffVG까지 gradient 흐름 확인 완료
    if delta.grad is None:
        print("\n[FAIL] delta.grad is None — gradient did not flow through DiffVG.")
    else:
        print("\n[PASS] Gradient flowed successfully.")


if __name__ == "__main__":
    main()
