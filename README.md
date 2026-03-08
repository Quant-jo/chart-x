# chart-x

DINO(ViT-S/16) contrastive learning으로 캔들스틱 차트 유사 패턴을 학습하고, GLM-4 LLM으로 암호화폐 USDT-M 선물 트레이딩 의사결정을 수행하는 시스템입니다.

## 개요

chart-x는 두 단계로 구성됩니다:

- **Part 1** (`part1_dino_training.py`): 데이터 수집 → DINO 학습 → 임베딩 → Faiss 인덱스 생성
- **Part 2** (`part2_llm_trading.py`): 3-mode DINO 임베딩 + 멀티타임프레임 + 자기개선 시스템 + Unified LLM 파이프라인 백테스팅

## 데이터셋

데이터셋은 포함되어 있지 않습니다. 사용자가 Binance 공개 API에서 직접 수집해야 합니다:

- https://data.binance.vision/

## 실행 환경

- Google Colab GPU
- Python 3.10+
- PyTorch
- timm
- faiss-cpu
- ccxt
- transformers

## 문서

`docs/` 폴더에 프로젝트 PDF 문서가 포함되어 있습니다.
