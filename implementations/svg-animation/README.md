# svg-animation (svg-keyframe-pipeline)

**실험**: LLM 기반 SVG 키프레임 애니메이션 생성 파이프라인

SVG 이미지를 입력받아 LLM이 애니메이션 키프레임 계획을 생성하고,
각 레이어(경로)에 모션을 할당해 애니메이션 SVG를 출력하는 연구용 파이프라인.

## 구조

```
scripts/
  run_case.py       케이스별 실행 진입점
  model_loader.py   LLM 로딩 (transformers)
  utils_svg.py      SVG 파싱·조작 유틸
prompts/            LLM 프롬프트 템플릿
cases/              테스트 입력 케이스
outputs/            생성 결과
```

## 원본

로컬 실험 코드 (`svg_keyframe_pipeline`) — private 레포 예정
