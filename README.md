# svg-research

SVG 기반 생성 모델 및 구조적 표현 학습 연구 — 구현체 및 실험 통합 저장소

**Author**: Jiwoo Won · [jiow2003@sookmyung.ac.kr](mailto:jiow2003@sookmyung.ac.kr)

---

## 구조

```
svg-research/
├── README.md
└── implementations/
    ├── svg-vae/        # SVG-VAE: 폰트 글리프 → SVG 커맨드 시퀀스 VAE
    ├── svg-fusion/     # SVG-Fusion: VP-VAE + VSDiT 텍스트 조건 벡터 생성
    ├── vector-prism/   # Vector-Prism: LLM 기반 SVG 레이어 분해 실험 기록
    └── svg-animation/  # SVG Keyframe Pipeline: LLM 기반 SVG 키프레임 애니메이션
```

## 구현체 요약

| 폴더 | 핵심 방법 | 상태 |
|---|---|---|
| `svg-vae` | VAE + LSTM/MDN으로 폰트 글리프 학습 | 구현 완료 |
| `svg-fusion` | VP-VAE + 디퓨전 트랜스포머(VSDiT) | 스모크 테스트 완료 |
| `vector-prism` | LLM 계획 → SVG 레이어 분해 실험 실행 기록 | 실험 완료 |
| `svg-animation` | LLM 키프레임 계획 → SVG 애니메이션 파이프라인 | 연구용 프로토타입 |
