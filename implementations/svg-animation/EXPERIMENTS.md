# 실험 일지 (Research Log)

이 문서는 `svg-animation` 레포에 있는 모든 실험을 시간 순서대로 정리한 연구 일지다.
각 실험의 **가설 → 방법 → 판정 기준 → 결론**을 코드에서 확인할 수 있는 사실만 근거로 기록했고,
실제 실행 로그(loss curve 등)가 이 클론에 보존되지 않은 부분은 "미보존"으로 명시했다
(원본 실행 서버의 `outputs/logs/`에 있음). 폴더/파일 구조는 [README.md](README.md) 참고.

## 연구 목표

텍스트 프롬프트만으로 SVG(벡터 그래픽) 장면에 자연스러운 애니메이션(연기 상승, 불꽃 흔들림,
열기구 이동 등)을 생성한다. 핵심 아이디어는 사전학습된 Text-to-Video diffusion 모델
(ModelScope T2V, CogVideoX)을 감독 신호로 삼아 SVG 도형의 모션 파라미터를 SDS(Score
Distillation Sampling)로 직접 최적화하는 것 — 별도의 모션 데이터셋이나 라벨 없이 T2V 모델이
암묵적으로 아는 "연기는 위로 퍼진다" 같은 사전 지식을 SVG 파라미터에 증류한다.

## 실험 타임라인 요약

| 단계 | 질문 | 방법 | 결론 | 상태 |
|---|---|---|---|---|
| 1. Feasibility | SDS gradient가 방향(모션) 신호를 실제로 주는가? | 원 하나 + velocity 파라미터, SDS/NFSD 비교 | 신호는 존재하지만 약하고 노이즈가 큼 → 구조적 prior 필요 | 폐기 (결론만 승계) |
| 2. Legacy Delta | 실제 장면에 path별 affine delta로 모션을 학습할 수 있는가? | `[tx,ty,rotate,scale]` × path, flat/hierarchical/keyframe 모드 | affine 4채널 + Circle/Rect 전용 구현으로는 bezier Path 기반 장면을 표현 못 함(§2.5) | 폐기, MLP로 전환 |
| 3. Core MLP | point 단위 오프셋으로 더 자연스러운 변형이 가능한가? | NeRF-PE 기반 Local/Global MLP + transition loss | 진행 중 — transition weight sweep 실행 중 | **현역** |
| 4. T2V 비교 | delta로 만든 모션을 여러 T2V 모델에 SDEdit으로 태우면 어떤 차이가 나는가? | frame0 반복(v1) → CogVideoX 추가(v2) → delta 모션 반영(v3) | v3가 최신 실험 설계; CLIP 정량 평가는 smoke만 완료 | 진행 중 (별도 트랙) |

---

## Stage 1 — Feasibility Probes (`01_feasibility_probes/`)

**배경**: 본격적으로 5개 도형짜리 장면(연기/불꽃/열기구)을 최적화하기 전에, 가장 단순한
"원 하나 + 왼쪽↔오른쪽 이동"만으로 SDS gradient가 방향을 알려주는지부터 검증했다.

| 파일 | 가설 | 방법 | 판정 기준 (코드에 내장) |
|---|---|---|---|
| `ball_direction_experiment.py` | Keyframe/supervision 없이 SDS만으로 좌→우 모션(`v_x`)이 학습되는가 | `x_t = x0 + t·v_x` 단일 스칼라 파라미터, supervised sanity check로 gradient flow부터 검증 후 SDS 실행. coarse-to-fine(32→64→256) 변형도 포함 | `abs(v_x) > 0.02` → SUCCESS |
| `gradient_direction_analysis.py` | 매 iteration의 gradient 부호가 일관되게 옳은 방향을 가리키는가 | 500 iter 동안 grad 부호/SNR 기록 후 시각화 | `neg_ratio>0.6 & SNR≥1.0`→정상, `SNR<1.0`→"방향은 맞으나 variance 과대", `neg_ratio≤0.6`→"평균 방향 자체가 틀림, keyframe prior 필요" |
| `nfsd_single_config_experiment.py` | NFSD(negative prompt 기반)가 SDS의 high-variance 문제를 줄이는가 | `δ_D = uncond − neg` (t≥200일 때만) + `δ_C = cond − uncond` | `v_x > 0.02` → SUCCESS |
| `nfsd_config_comparison.py` | NFSD 효과가 negative prompt 자체 때문인가, 단순 CFG scale 상승 때문인가 | baseline/quality/motion/semantic/cfg15-only 5개 설정 비교 | `SNR>0.1`→"NFSD 효과적", `cfg15_only`와 SNR 차이 `<0.01`→"CFG만 중요" |
| `sds_loss_direction_validation.py` | 올바른 방향의 SDS **loss 값** 자체가 더 낮은가(gradient 말고 loss 레벨 검증) | right/left/still 각 100 샘플 평균 loss 비교, 2개 prompt | `right 평균 loss`가 가장 낮으면 정상 |

**종합 결론(추정 근거: 다음 단계 설계)**: 위 5개 실험은 모두 "원 하나짜리 최소 실험"에 머물렀고,
실제 장면(2번 단계)에서는 SDS 신호만으로는 부족하다고 보고 `fixed_paths`(고정 그룹 마스킹),
`mono_groups`(단조 이동 제약), `kf_bias`(keyframe 초기값 bias) 같은 명시적 구조적 prior를
`common/scene_configs.py`에 미리 심어뒀다 — 1단계에서 얻은 "노이즈가 커서 구조적 유도가
필요하다"는 결론이 반영된 설계로 보인다.

> 실행 로그: 이 클론에는 보존되어 있지 않음(원본 서버 `outputs/logs/` 참고).

---

## Stage 2 — Legacy Delta Pipeline (`02_legacy_delta_pipeline/`)

**배경**: 1단계에서 확인한 신호를 실제 3개 장면(smoke/campfire/balloon, `common/scene_configs.py`)에
적용. 각 SVG path에 `[tx, ty, rotate, scale]` 4채널 delta를 직접 최적화하는 방식.

| 파일 | 역할 |
|---|---|
| `delta_gradient_flow_check.py` | 프로젝트 최초 스크립트. SDS 없이 dummy loss로 delta→DiffVG gradient 연결만 확인 |
| `keyframe_delta.py` | CSS keyframe 스타일: group delta + path delta 계층 구조, K개 keyframe을 선형보간 |
| `vmc_motion_loss.py` | VMC(Video Motion Customization) 방식 3종 loss — appearance/motion 신호 분리 시도(A-1 T축 평균 제거, A-2 temporal attention 정렬, A-3 kinematic smoothness) |
| `mse_gradient_sanity_check.py` | SDS 대신 MSE로 delta_applicator 파이프라인만 단독 검증 |
| `train_delta_pipeline.py` | 이 단계의 학습 진입점. flat/hierarchical/keyframe 3가지 delta 모드 지원 |

**⚠ 코드 검토 중 발견한 이슈 (수정하지 않고 보고만 — 사용자 확인 필요)**:
`common/delta_applicator.py`의 `apply_delta()`는 `pydiffvg.Circle`과 `pydiffvg.Rect`만
처리하고 그 외 타입은 `NotImplementedError`를 던진다. 그런데 `common/scene_configs.py`의
`make_smoke`/`make_campfire`/`make_balloon`은 전부 `pydiffvg.Path`(bezier 다각형)로 도형을
만든다. 즉 **정적 분석 기준으로는 `train_delta_pipeline.py --exp smoke`가 첫 `apply_delta()`
호출에서 곧바로 예외를 던져야 정상**이다. 두 가지 가능성이 있다:
1. 실제로는 이 조합이 실행된 적이 없고(항상 원본 서버의 다른 apply_delta 버전을 썼거나),
2. 이 클론에 없는 원본 서버 코드에 Path를 처리하는 별도 분기가 있었을 수 있다.

이 불일치는 오히려 **왜 3단계(MLP)로 넘어갔는지**를 잘 설명한다 — 3단계의
`point_offset_mlp.py`는 도형 타입을 구분하지 않고 `shape.points`(좌표 배열)를 직접 다루므로
Path 여부와 무관하게 동작한다.

> 실행 로그: 이 클론에는 보존되어 있지 않음(원본 서버 `outputs/logs/` 참고).

---

## Stage 3 — Core MLP Pipeline (`03_core_mlp_pipeline/`) — 현역

**배경**: 2단계의 "affine 4채널 + 도형별 최적화"로는 개별 point 단위의 섬세한 변형(연기가
퍼지면서 형태가 바뀌는 것 등)을 표현할 수 없다는 한계를 딛고, Dynamic Typography/LiveSketch
방식을 참고해 point별 신경망 오프셋으로 업그레이드했다.

| 파일 | 역할 |
|---|---|
| `point_offset_mlp.py` | `PointMLP`(point별 local offset) + `GlobalMLP`(path별 7채널 global affine: tx,ty,rot,sx,sy,shear_x,shear_y). NeRF 스타일 positional encoding + coarse-to-fine annealing 포함 |
| `triangle_shape_loss.py` | Delaunay 삼각분할 기반 "연속 프레임 간 내각 변화 최소화" loss — 형태가 급격히 뒤틀리는 것 방지 |
| `train_mlp_pipeline.py` | 이 단계의 학습 진입점. 홀짝 iteration으로 local/global을 번갈아 학습(LiveSketch 방식), `--trans_w`로 transition loss 가중치 조절 |
| `run_transition_weight_sweep.sh` | transition loss 가중치(100/500/1000)를 스윕하는 **현재 진행 중인 실험** |

**현재 열려 있는 질문**: transition weight가 얼마일 때 "형태 보존"과 "모션 표현력" 사이
최적 지점인가 — `run_transition_weight_sweep.sh`가 이를 위해 설계된 스윕이다.

> 실행 로그: 이 클론에는 보존되어 있지 않음(원본 서버 `outputs/logs/` 참고).

---

## Stage 4 — T2V Model Comparison (`04_t2v_model_comparison/`) — 별도 트랙, 실제 결과 존재

**배경**: 위 학습 파이프라인과 독립적으로, "SVG로 만든 delta 모션을 여러 T2V 모델에 SDEdit으로
바로 태우면 어떤 모델이 더 자연스러운 결과를 내는가"를 비교하는 트랙. 이 트랙은 **이 클론에
실제 산출물이 남아있는 유일한 단계**다.

| 버전 | 방식 |
|---|---|
| `v1_frame0_progressive_noise_sdedit.py` | frame0 이미지 고정 + 프레임 인덱스별로 다른 noise level(f0=100, f1~7=400, f8~15=600)만 부여 — 실제 모션 없음 |
| `v2_add_cogvideox_sdedit.py` | v1 + CogVideoX-5b T2V SDEdit 비교군 추가, 여전히 frame0 고정 |
| `v3_delta_guided_multi_model_sdedit.py` | `delta_applicator.apply_delta`로 실제 모션이 반영된 프레임 시퀀스를 만들어 SDEdit — 이 트랙의 최종 설계 |

### 실제 산출 데이터 (이 클론에 보존됨)

`inference_test/frames/`에 캐시된 delta 프레임 조합 — 모델별로 필요한 프레임 수가 다름을 보여준다:

| 캐시 폴더 | 의미 |
|---|---|
| `delta_smoke_s45.0_T16` | ModelScope용(T=16), tx/ty 최대 45px |
| `delta_smoke_s36.0_T13` | CogVideoX-SDEdit용(T=13 latent frame), tx/ty 최대 36px |
| `delta_campfire_s22.5_T16`, `delta_balloon_s60.0_T16` | ModelScope용 |

`inference_test/modelscope/`에 생성된 gif 3개(`smoke.gif`, `campfire.gif`, `balloon.gif`)와
`clip_scores.csv`의 정량 평가:

| model | experiment | frame0 CLIP | frame7 CLIP | mean CLIP |
|---|---|---|---|---|
| modelscope | smoke | 0.2510 | 0.2884 | 0.2679 |

**주의**: gif는 smoke/campfire/balloon 3개 모두 생성되어 있지만 CLIP score는 **smoke 1건만**
기록되어 있다 — campfire/balloon은 `v3_delta_guided_multi_model_sdedit.py --clip` 재실행으로
채워야 완전한 비교표가 된다. frame0(0.251) → frame7(0.288)로 CLIP score가 오히려 상승한 것은
"애니메이션이 진행될수록 prompt와의 정합도가 개선된다"는 긍정적 신호로 읽을 수 있으나, 샘플이
1건뿐이라 결론을 내리기엔 이르다.

---

## 알려진 한계 / 후속 작업 (TODO)

- [ ] **(중요)** `delta_applicator.apply_delta`가 Path 도형을 지원하지 않는 문제(Stage 2 참고) 확인 및 필요 시 수정
- [ ] `04_t2v_model_comparison`의 campfire/balloon CLIP score 재계산 (`--clip` 옵션)
- [ ] `run_videocrafter2()`는 3개 버전 모두 `NotImplementedError` 스텁 상태 — VideoCrafter2 비교를 원하면 구현 필요
- [ ] Stage 1~3은 이 클론에 실행 로그가 없음 — 정량적 결과(loss curve, 최종 성공/실패 여부)는 원본 서버 `outputs/logs/`에서 가져와 이 문서에 채워 넣을 것을 권장
- [ ] Stage 3(`03_core_mlp_pipeline`)의 transition weight sweep 결과가 나오면 최적 `--trans_w` 값을 이 문서에 기록

## 재현 방법

각 단계 실행 명령은 [README.md의 "실행 방법"](README.md#실행-방법-예시) 참고.
