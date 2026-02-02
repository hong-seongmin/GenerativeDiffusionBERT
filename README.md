# 🌀 Generative Diffusion BERT (kf-deberta-gen)


[![Hugging Face Model](https://img.shields.io/badge/🤗%20Model-kf--deberta--gen-blue)](https://huggingface.co/solonsophy/kf-deberta-gen)
[![Hugging Face Space](https://img.shields.io/badge/🤗%20Space-Demo-green)](https://huggingface.co/spaces/solonsophy/kf-deberta-gen)

**BERT 기반 한국어 Diffusion 생성 모델** - MDLM/LLaDA 방법론을 적용한 Discrete Diffusion Language Model

---

## 🎯 프로젝트 개요

이 프로젝트는 기존 Masked Language Model(MLM)을 **Discrete Diffusion Model**로 확장하여 **텍스트 생성**이 가능하도록 만든 **실험적(PoC) 구현**입니다.

> ⚠️ **주의**: 이 모델은 개념 검증(Proof of Concept) 단계입니다. 생성 품질이 불안정하며, 반복 생성 등의 문제가 있을 수 있습니다.

### 핵심 아이디어
- 기존 MLM: 15% 고정 마스킹으로 빈칸 채우기만 가능
- **Diffusion MLM**: 0~100% 연속 마스킹 비율로 학습 → **전체 시퀀스 생성 가능**

### 기반 모델
- [**kakaobank/kf-deberta-base**](https://huggingface.co/kakaobank/kf-deberta-base): 카카오뱅크의 금융특화 한국어 DeBERTa-v2 모델

---

## 📂 파일 구조

```
├── Chat_Model_Training.py      # Diffusion 채팅 파인튜닝
├── Diffusion_Chat_Inference.py # 추론 (Iterative Denoising)
```

---

## 🔬 학습 방법론

### 1. Chat Fine-tuning (Diffusion)

| 항목 | 설정 |
|------|------|
| Noise Schedule | Cosine (`α_t = cos²((t+s)/(1+s) × π/2)`) |
| Masking Ratio | `t ~ U[0, 1]` → 0% ~ 100% |
| Loss Weighting | Linear (높은 마스킹 비율에 더 큰 가중치) |

```
포맷: [CLS] <질문> [SEP] <답변> [PAD...]

- 질문(Q): 항상 그대로 유지 (Condition)
- 답변(A): 마스킹 대상 (Generation Target)
```

### 2. Inference (Iterative Denoising)

```python
# 초기: [CLS] 질문 [SEP] [MASK] [MASK] ... [MASK]
# 각 스텝에서 confidence 높은 토큰부터 unmask
# 15~30 스텝 후: [CLS] 질문 [SEP] 완성된 답변
```

---

## 🚀 Quick Start

### 설치

```bash
pip install torch transformers datasets huggingface_hub
```

### 추론

```python
from transformers import AutoTokenizer, AutoModelForMaskedLM

model = AutoModelForMaskedLM.from_pretrained("solonsophy/kf-deberta-gen")
tokenizer = AutoTokenizer.from_pretrained("solonsophy/kf-deberta-gen")

# Diffusion_Chat_Inference.py 참조
```

---

## 📊 사용 데이터셋

| 데이터셋 | 라이선스 |
|----------|----------|
| OpenLab-NLP/tiny-singleturn-chat-ko | MIT |
| davidkim205/kollm-converations | Apache-2.0 |
| heegyu/hh-rlhf-ko | MIT |
| nlpai-lab/kullm-v2 | Apache-2.0 |
| heegyu/OIG-small-chip2-ko | Apache-2.0 |
| AIdenU/orca_dpo_data_ko | Apache-2.0 |

---

## 🙏 Acknowledgments

본 모델은 [DDOK.AI](https://huggingface.co/DDOKAI)로부터 제공받은 컴퓨팅 리소스를 활용하여 학습되었습니다.

---

## 📜 라이선스

이 프로젝트는 **Apache-2.0 라이선스**로 배포됩니다.

| 분류 | 항목 | 라이선스 |
|------|------|----------|
| **기반 모델** | kakaobank/kf-deberta-base | MIT |

---