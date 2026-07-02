# "delta 값이 pydiffvg 도형 객체에 올바르게 적용되는가"
# 전체 파이프라인에서 이 파일의 위치:
# [SVG 파일] → 파싱 → [pydiffvg 도형 객체] → apply_delta() → [프레임별 도형 객체] → DiffVG 렌더링 → [픽셀]
# 이 파일은 "pydiffvg 도형 객체 → 프레임별 도형 객체" 담당
import copy
import torch # tensor 연산 + gradient 계산
import pydiffvg # DiffVG의 Python 인터페이스. (Circle 같은 SVG 도형 객체 제공)


def apply_delta(svg_paths: list, delta: torch.Tensor, accum: bool = False) -> list[list]:
    # 입력 : 도형 리스트 + delta tensor, 출력 : 프레임별 도형 리스트
    """
    SVG 도형 리스트 + delta tensor → 프레임별 도형 리스트 반환
    delta 안의 숫자(tx, ty, scale)대로 도형을 이동/크기 변환한 결과를 T_frames개 만들어줌
    """
    # delta.shape = (N_paths, T_frames, 4)
    # N_paths  : SVG 안의 도형 개수
    # T_frames : 애니메이션 프레임 수 (사람이 처음에 고정해서 결정)
    # 4        : tx, ty, rotate, scale
    N_paths, T_frames, C = delta.shape

    # 입력값 검증
    assert C == 4, "delta last dim must be 4: [tx, ty, rotate, scale]"
    assert len(svg_paths) == N_paths

    # accum=True: delta를 속도로 해석, 누적합으로 절대 변위 계산
    # accum=False: delta 자체가 각 프레임의 절대 변위 (기존 방식)
    effective_delta = delta.cumsum(dim=1) if accum else delta

    frames = [] # 최종 출력: frames[t][i] = t번째 프레임의 i번째 도형

    # T_frames개의 프레임을 하나씩 만든다
    for t in range(T_frames):
        frame_shapes = []
        # 이 프레임에서 각 도형에 delta 적용
        for i, shape in enumerate(svg_paths):
            # i번째 도형의 t번째 프레임 transform 값 꺼내기
            tx    = effective_delta[i, t, 0]  # x축 이동량
            ty    = effective_delta[i, t, 1]  # y축 이동량
            # rotate = effective_delta[i, t, 2]  # TODO: 2D 회전 (미구현)
            # scale: additive 방식 — delta[3]=0이면 scale=1.0 (크기 그대로)
            scale = 1.0 + effective_delta[i, t, 3]

            if isinstance(shape, pydiffvg.Circle):
                # center + (tx, ty) → 도형 이동
                # torch.stack([tx, ty]): tx, ty를 [tx, ty] tensor로 합치기
                # 이 연산이 delta와 연결되어 있어서
                # 나중에 loss.backward() 시 delta.grad로 gradient가 흐름
                new_center = shape.center + torch.stack([tx, ty])
                new_radius = shape.radius * scale
                new_shape = pydiffvg.Circle(
                    radius=new_radius,
                    center=new_center,
                )
            elif isinstance(shape, pydiffvg.Rect):
                # p_min, p_max 둘 다 (tx, ty)만큼 이동
                # scale은 중심 기준으로 적용
                offset = torch.stack([tx, ty])
                center = (shape.p_min + shape.p_max) / 2
                half = (shape.p_max - shape.p_min) / 2 * scale

                new_p_min = center + offset - half
                new_p_max = center + offset + half
                new_shape = pydiffvg.Rect(
                    p_min=new_p_min,
                    p_max=new_p_max,
                )
            else:
                raise NotImplementedError(f"Unsupported shape type: {type(shape)}")

            frame_shapes.append(new_shape) # 이 프레임에 도형 추가
        frames.append(frame_shapes) # 완성된 프레임 추가

    return frames


# ---------------------------------------------------------------------------
# Manual test
# apply_delta가 올바르게 동작하는지 눈으로 확인
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # ── 하이퍼파라미터: 사람이 직접 결정 ────────────────────
    N_paths  = 1 # SVG 안의 도형 개수 (실제론 SVG 파싱해서 자동으로 셈)
    T_frames = 4 # 몇 프레임짜리 애니메이션 만들 건지

    # ── 테스트용 원 생성 ─────────────────────────────────────
    # 실제론 pydiffvg.parse_svg()로 SVG 파일에서 불러옴
    circle = pydiffvg.Circle(
        radius=torch.tensor(10.0),
        center=torch.tensor([0.0, 0.0]),
    )
    svg_paths = [circle]

    # ── delta 초기화 ─────────────────────────────────────────
    # 처음엔 전부 0 → SDS loss 학습 후 의미있는 값으로 바뀜
    delta = torch.zeros(N_paths, T_frames, 4) # 전부 0으로 초기화
    delta[0, :, 0] = 10.0   # ← 테스트용. 실제 학습 시엔 이 줄 없이 0에서 시작
    delta[0, :, 1] = 20.0   
    delta[0, :, 3] = 1.0 

    # nn.Parameter: optimizer가 이 값을 업데이트할 수 있게 선언
    # gradient가 여기로 흘러와야 학습이 됨   
    delta = torch.nn.Parameter(delta)

    # ── apply_delta 실행 ─────────────────────────────────────
    frames = apply_delta(svg_paths, delta)
    # 예상 출력: 모든 프레임에서 center=(10, 20), radius=10
    # center에 grad_fn이 붙어있으면 gradient 연결 성공
    for t, frame_shapes in enumerate(frames):
        c = frame_shapes[0]
        print(f"frame {t}: center={c.center}, radius={c.radius}")
