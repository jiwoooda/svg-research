# svg-animation

SVG를 Score Distillation Sampling(SDS)으로 애니메이션화하는 리서치 코드.
코드는 4개의 파이프라인 세대/트랙으로 나뉘어 있고, 폴더도 그 구분대로 물리적으로 분리되어 있다.

> 각 단계의 가설·방법·판정 기준·결론(연구 일지)은 **[EXPERIMENTS.md](EXPERIMENTS.md)** 참고.
> 이 문서(README)는 폴더/파일 구성과 실행 방법을 다룬다.

## 구성

| 폴더 | 내용 |
|---|---|
| `common/` | 여러 파이프라인이 공유하는 모듈 |
| `01_feasibility_probes/` | 원(circle) 하나 + velocity 파라미터로 SDS 방향 신호를 검증하는 실험들 |
| `02_legacy_delta_pipeline/` | smoke/campfire/balloon 장면에 path별 `[tx, ty, rotate, scale]` affine delta를 최적화하는 파이프라인 |
| `03_core_mlp_pipeline/` | point별 MLP 오프셋 + global affine으로 모션을 생성하는 파이프라인 — **현재 실사용 중** |
| `04_t2v_model_comparison/` | SVG delta 모션을 여러 T2V 모델(ModelScope/CogVideoX)에 SDEdit으로 태워 비교하는 트랙 |

## 폴더 구조 & 파일 역할

```
svg-animation/
├── common/
│   ├── scene_configs.py                     smoke/campfire/balloon 장면 정의 (Experiment dataclass)
│   ├── sds_loss.py                          ModelScope T2V용 DreamFusion SDS loss
│   ├── delta_applicator.py                  [tx,ty,rotate,scale] delta를 pydiffvg 도형에 적용
│   └── render_utils.py                      DiffVG 렌더링(render_frame), GIF 저장(save_gif),
│                                             T2V 텍스트 임베딩(get_text_embeddings, encode_text)
│
├── 01_feasibility_probes/
│   ├── ball_direction_experiment.py         원 하나 + SDS만으로 좌우 모션이 학습되는지 검증 (공용 유틸 포함, 아래 4개가 import)
│   ├── gradient_direction_analysis.py       gradient 부호/SNR 분석 + 시각화
│   ├── nfsd_single_config_experiment.py     NFSD(negative prompt 보완) 단일 설정 실험
│   ├── nfsd_config_comparison.py            NFSD 5개 설정(baseline/quality/motion/semantic/cfg15) 비교
│   ├── sds_loss_direction_validation.py     "오른쪽이 왼쪽보다 loss가 낮은가" 100-sample 검증
│   └── run_ball_experiment.sh
│
├── 02_legacy_delta_pipeline/
│   ├── delta_gradient_flow_check.py         delta→DiffVG gradient 연결만 확인하는 최소 sanity check
│   ├── keyframe_delta.py                    CSS keyframe 스타일 (group+path 계층적 delta)
│   ├── vmc_motion_loss.py                   VMC 방식 3종 loss(A-1/A-2/A-3, appearance-motion 분리)
│   ├── mse_gradient_sanity_check.py         SDS 대신 MSE로 delta_applicator 파이프라인만 검증
│   ├── train_delta_pipeline.py              학습 진입점 (flat/hierarchical/keyframe delta 모드)
│   └── run_baseline.sh / run_masked.sh / run_keyframe_baseline.sh / run_5k_iterations.sh
│
├── 03_core_mlp_pipeline/
│   ├── point_offset_mlp.py                  NeRF-PE 기반 LocalMLP/GlobalMLP, apply_global_local
│   ├── triangle_shape_loss.py               Delaunay 삼각분할 기반 프레임 간 각도 보존(transition) loss
│   ├── train_mlp_pipeline.py                학습 진입점
│   └── run_transition_weight_sweep.sh
│
└── 04_t2v_model_comparison/
    ├── v1_frame0_progressive_noise_sdedit.py  frame0 고정 + 프레임별 noise level만 다르게 주는 방식
    ├── v2_add_cogvideox_sdedit.py             v1에 CogVideoX-5b T2V SDEdit 비교군 추가
    ├── v3_delta_guided_multi_model_sdedit.py  delta 기반 실제 모션을 반영한 최신 버전(v1→v2→v3 순으로 발전)
    └── inference_test/                        결과 데이터 (frames/, modelscope/, clip_scores.csv)
```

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

## 외부 환경 의존성

- **pydiffvg**: C++/CUDA로 컴파일해야 하는 SVG 미분가능 렌더러. 빌드 후 컴파일된 라이브러리
  경로가 필요하면 각 스크립트 상단의 `sys.path.insert` 부분에 주석으로 남겨둔 자리에 추가.
- **CUDA GPU**: 모든 학습/추론 스크립트가 `torch.cuda`를 사용하며 사실상 GPU 없이는 실행 불가.
- **HuggingFace 모델 가중치**: `damo-vilab/text-to-video-ms-1.7b`, `THUDM/CogVideoX-5b(-I2V)` 등을
  최초 실행 시 다운로드한다. 기본 캐시 경로는 레포 루트의 `hf_cache/`다.
