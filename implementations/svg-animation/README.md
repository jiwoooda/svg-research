# svg-animation

SVG를 Score Distillation Sampling(SDS)으로 애니메이션화하는 리서치 코드.
전체 개발 과정은 아래 4개 단계로 나뉘며, 폴더도 그 순서대로 물리적으로 분리되어 있다.

> 각 단계의 가설·방법·판정 기준·결론(연구 일지)은 **[EXPERIMENTS.md](EXPERIMENTS.md)** 참고.
> 이 문서(README)는 코드/폴더 구조와 실행 방법을 다룬다.

## 전체 흐름

| 순서 | 폴더 | 무엇을 검증/구현했나 | 왜 다음 단계로 넘어갔나 |
|---|---|---|---|
| 1 | `01_feasibility_probes/` | 원(circle) 하나 + velocity 파라미터만으로 "SDS gradient가 방향 신호를 주는가"를 검증 | 방향 신호 자체는 확인됐지만 실제 장면(연기/불꽃/열기구)엔 다중 도형·그룹 구조가 필요 |
| 2 | `02_legacy_delta_pipeline/` | smoke/campfire/balloon 장면에 대해 path별 `[tx, ty, rotate, scale]` delta를 직접 최적화 | affine 4채널만으로는 point 단위의 자연스러운 변형(연기가 퍼지는 모양 등)을 표현할 수 없음 |
| 3 | `03_core_mlp_pipeline/` | point별 MLP 오프셋 + global affine(Dynamic Typography 방식)으로 업그레이드. **현재 실사용 중인 메인 파이프라인** | — (현역) |
| 4 | `04_t2v_model_comparison/` | 학습 파이프라인과 별개로, SVG delta를 여러 T2V 모델(ModelScope/CogVideoX)에 SDEdit으로 태워서 비교하는 독립 트랙 | — (별도 트랙, 위 1~3과 병행) |

`common/`은 2번·3번(또는 2번·4번) 파이프라인이 동시에 참조하는 공용 모듈 모음이다.

## 폴더 구조 & 파일 역할

```
svg-animation/
├── common/                                  여러 파일이 공유하는 모듈
│   ├── scene_configs.py                     smoke/campfire/balloon 장면 정의 (Experiment dataclass)
│   ├── sds_loss.py                          ModelScope T2V용 DreamFusion SDS loss
│   ├── delta_applicator.py                  [tx,ty,rotate,scale] delta를 pydiffvg 도형에 적용
│   └── render_utils.py                      DiffVG 렌더링(render_frame)/GIF 저장(save_gif)/
│                                             T2V 텍스트 임베딩(get_text_embeddings, encode_text) —
│                                             원래 7개 파일에 중복 정의돼 있던 걸 통합
│
├── 01_feasibility_probes/                   최초 타당성 실험 (원 하나, 실제 장면 없음)
│   ├── ball_direction_experiment.py         공용 유틸(build_pixel_frames 등) + 기본 실험 — 아래 4개가 이 파일을 import
│   ├── gradient_direction_analysis.py       gradient 부호/SNR 분석 + 시각화
│   ├── nfsd_single_config_experiment.py     NFSD(negative prompt 보완) 단일 설정 실험
│   ├── nfsd_config_comparison.py            NFSD 5개 설정(baseline/quality/motion/semantic/cfg15) 비교
│   ├── sds_loss_direction_validation.py     "오른쪽이 왼쪽보다 loss가 낮은가" 100-sample 검증
│   └── run_ball_experiment.sh
│
├── 02_legacy_delta_pipeline/                 1세대: path별 affine delta 파이프라인
│   ├── delta_gradient_flow_check.py         프로젝트 최초 스크립트 — delta→DiffVG gradient 연결만 확인
│   ├── keyframe_delta.py                    CSS keyframe 스타일 (group+path 계층적 delta)
│   ├── vmc_motion_loss.py                   VMC 방식 3종 loss(A-1/A-2/A-3, appearance-motion 분리)
│   ├── mse_gradient_sanity_check.py         SDS 대신 MSE로 delta_applicator 파이프라인만 검증
│   ├── train_delta_pipeline.py              1세대 진입점 (flat/hierarchical/keyframe delta 모드)
│   └── run_baseline.sh / run_masked.sh / run_keyframe_baseline.sh / run_5k_iterations.sh
│
├── 03_core_mlp_pipeline/                     2세대(현역): point별 MLP 오프셋 + global affine
│   ├── point_offset_mlp.py                  NeRF-PE 기반 LocalMLP/GlobalMLP, apply_global_local
│   ├── triangle_shape_loss.py               Delaunay 삼각분할 기반 프레임 간 각도 보존(transition) loss
│   ├── train_mlp_pipeline.py                2세대 진입점
│   └── run_transition_weight_sweep.sh
│
└── 04_t2v_model_comparison/                  별도 트랙: SVG delta → 여러 T2V 모델 SDEdit 비교
    ├── v1_frame0_progressive_noise_sdedit.py  최초 버전: frame0 고정 + 프레임별 noise level만 다르게
    ├── v2_add_cogvideox_sdedit.py             CogVideoX-5b T2V SDEdit 비교군 추가
    ├── v3_delta_guided_multi_model_sdedit.py  delta 기반 실제 모션 반영 — 이 트랙의 최신/최종본
    └── inference_test/                        결과 데이터 (frames/, modelscope/, clip_scores.csv)
```

> **이름 관련 주의사항**: 원래 이 트랙의 세 파일은 전부 `inference_test*.py`라는 비슷한 이름이었고,
> 접미사 없는 `inference_test.py`가 오히려 가장 나중에 작성된 최종본이었다(`_sdedit.py` →
> `_sdedit_cog.py` → 접미사 없음 순으로 진화). 파일명 알파벳 순서와 실제 개발 순서가 반대였던
> 부분이라 `v1/v2/v3` 접두사로 순서를 명시했다.

## old → new 파일명 매핑

| 옛 이름 | 새 이름 (새 위치) |
|---|---|
| `experiments.py` | `common/scene_configs.py` |
| `sds_loss.py` | `common/sds_loss.py` |
| `delta_applicator.py` | `common/delta_applicator.py` |
| `ball_sds_experiment.py` | `01_feasibility_probes/ball_direction_experiment.py` |
| `grad_direction_experiment.py` | `01_feasibility_probes/gradient_direction_analysis.py` |
| `nfsd_experiment.py` | `01_feasibility_probes/nfsd_single_config_experiment.py` |
| `grad_direction_nfsd_compare.py` | `01_feasibility_probes/nfsd_config_comparison.py` |
| `loss_direction_test.py` | `01_feasibility_probes/sds_loss_direction_validation.py` |
| `run_ball_exp.sh` | `01_feasibility_probes/run_ball_experiment.sh` |
| `test_gradient.py` | `02_legacy_delta_pipeline/delta_gradient_flow_check.py` |
| `keyframe_delta.py` | `02_legacy_delta_pipeline/keyframe_delta.py` (이름 유지) |
| `vmc_sds_loss.py` | `02_legacy_delta_pipeline/vmc_motion_loss.py` |
| `mse_test.py` | `02_legacy_delta_pipeline/mse_gradient_sanity_check.py` |
| `train_delta.py` | `02_legacy_delta_pipeline/train_delta_pipeline.py` |
| `run_5k.sh` / `run_baseline.sh` / `run_kf_baseline.sh` / `run_masked.sh` | `02_legacy_delta_pipeline/run_5k_iterations.sh` 등 (baseline/masked는 이름 유지) |
| `point_mlp.py` | `03_core_mlp_pipeline/point_offset_mlp.py` |
| `shape_loss.py` | `03_core_mlp_pipeline/triangle_shape_loss.py` |
| `train_mlp.py` | `03_core_mlp_pipeline/train_mlp_pipeline.py` |
| `run_trans_sweep.sh` | `03_core_mlp_pipeline/run_transition_weight_sweep.sh` |
| `inference_test_sdedit.py` | `04_t2v_model_comparison/v1_frame0_progressive_noise_sdedit.py` |
| `inference_test_sdedit_cog.py` | `04_t2v_model_comparison/v2_add_cogvideox_sdedit.py` |
| `inference_test.py` | `04_t2v_model_comparison/v3_delta_guided_multi_model_sdedit.py` |

## 실행 방법 (예시)

```bash
# 1) 타당성 실험
cd 01_feasibility_probes && python ball_direction_experiment.py --baseline

# 2) 1세대 delta 파이프라인
cd 02_legacy_delta_pipeline && python train_delta_pipeline.py --exp smoke --delta_mode flat

# 3) 2세대 MLP 파이프라인 (현역)
cd 03_core_mlp_pipeline && python train_mlp_pipeline.py --exp smoke --trans_w 500 --mask

# 4) T2V 모델 비교
cd 04_t2v_model_comparison && python v3_delta_guided_multi_model_sdedit.py --model all --exp all --clip
```

모든 스크립트는 실행 파일 기준 상대경로로 `../outputs/`, `../common/`을 찾도록 되어 있어
이 레포를 어디로 옮기거나 복사해도 내부 구조만 유지하면 그대로 동작한다.

## 이 클론에서 채워야 할 외부 환경 의존성

코드 내부의 import·경로는 모두 정리했지만, 아래는 원래 실행 서버(Linux + GPU)에 종속적이라
이 클론만으로는 해결할 수 없다. 실제로 돌리려면 각자 환경에 맞게 준비해야 한다.

- **pydiffvg**: C++/CUDA로 컴파일해야 하는 SVG 미분가능 렌더러. 빌드 후 컴파일된 라이브러리
  경로가 필요하면 각 스크립트 상단의 `sys.path.insert` 부분에 주석으로 남겨둔 자리에 추가.
- **CUDA GPU**: 모든 학습/추론 스크립트가 `torch.cuda`를 사용하며 사실상 GPU 없이는 실행 불가.
- **HuggingFace 모델 가중치**: `damo-vilab/text-to-video-ms-1.7b`, `THUDM/CogVideoX-5b(-I2V)` 등을
  최초 실행 시 다운로드한다. 기본 캐시 경로는 레포 루트의 `hf_cache/`로 상대화해뒀다.
