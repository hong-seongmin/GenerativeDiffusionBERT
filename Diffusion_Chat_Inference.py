#!/usr/bin/env python3

import torch
import torch.nn.functional as F
import math
from transformers import AutoTokenizer, AutoModelForMaskedLM

# ============================================================================
# 설정
# ============================================================================
device = "cuda" if torch.cuda.is_available() else "cpu"

# 학습된 모델 경로
MODEL_PATH = "solonsophy/kf-deberta-gen"

# 학습 시 사용한 설정과 동일하게
MAX_LEN = 256
Q_MAX_LEN = 100
A_MAX_LEN = MAX_LEN - Q_MAX_LEN - 3

print(f"🚀 Device: {device}")
print(f"📦 Loading Model from {MODEL_PATH}...")

try:
    model = AutoModelForMaskedLM.from_pretrained(MODEL_PATH).to(device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    print("✅ 모델 로드 성공!")
except Exception as e:
    print(f"❌ 모델 로드 실패: {e}")
    exit(1)

model.eval()

# Special token IDs
MASK_ID = tokenizer.mask_token_id
PAD_ID = tokenizer.pad_token_id
CLS_ID = tokenizer.cls_token_id
SEP_ID = tokenizer.sep_token_id

print(f"   MASK: {MASK_ID}, PAD: {PAD_ID}, CLS: {CLS_ID}, SEP: {SEP_ID}")


class HeunDiffusionGenerator:
    """
    Heun Method를 사용한 Diffusion 생성기
    
    Heun method는 2차 ODE solver로:
    1. Predictor step: 현재 상태에서 예측
    2. Corrector step: 예측된 상태에서 다시 예측
    3. 두 예측의 평균을 사용하여 최종 토큰 결정
    
    형식: [CLS] <question> [SEP] <answer> [PAD...]
    """
    
    def __init__(
        self, 
        model, 
        tokenizer, 
        num_steps: int = 15,
        temperature: float = 0.8,
        top_k: int = 50,
        heun_weight: float = 0.5,  # Heun corrector의 가중치
        strategy: str = "confidence"
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.num_steps = num_steps
        self.temperature = temperature
        self.top_k = top_k
        self.heun_weight = heun_weight
        self.strategy = strategy
        self.device = next(model.parameters()).device
    
    def _get_logits(self, input_ids, attention_mask):
        """모델에서 logits 추출"""
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits
    
    def _process_logits(self, logits, temperature, top_k):
        """Temperature와 top-k filtering 적용"""
        # Temperature scaling
        logits = logits / temperature
        
        # Top-k filtering
        if top_k > 0:
            top_k_values, _ = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
            threshold = top_k_values[:, -1].unsqueeze(-1)
            logits = torch.where(logits < threshold, float('-inf'), logits)
        
        return logits
    
    def _sample_tokens(self, logits):
        """Logits에서 토큰 샘플링 및 확률 반환"""
        probs = F.softmax(logits, dim=-1)
        sampled_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)
        confidences = probs.gather(1, sampled_tokens.unsqueeze(-1)).squeeze(-1)
        return sampled_tokens, confidences, probs
    
    def _heun_step(
        self, 
        input_ids, 
        attention_mask, 
        mask_positions,
        tokens_per_step,
        verbose=False
    ):
        """
        Heun method를 사용한 단일 diffusion step
        
        Returns:
            input_ids: 업데이트된 input_ids
            unmasked_count: 이번 스텝에서 unmask한 토큰 수
        """
        if len(mask_positions) == 0:
            return input_ids, 0
        
        # ===================================================================
        # Predictor Step: 현재 상태에서 예측
        # ===================================================================
        logits_predictor = self._get_logits(input_ids, attention_mask)
        mask_logits_pred = logits_predictor[0, mask_positions]
        mask_logits_pred = self._process_logits(
            mask_logits_pred, 
            self.temperature, 
            self.top_k
        )
        
        sampled_tokens_pred, confidences_pred, probs_pred = self._sample_tokens(mask_logits_pred)
        
        # ===================================================================
        # Corrector Step: 예측된 토큰으로 임시 업데이트 후 다시 예측
        # ===================================================================
        # 임시 input_ids 생성 (원본은 보존)
        input_ids_temp = input_ids.clone()
        input_ids_temp[0, mask_positions] = sampled_tokens_pred
        
        logits_corrector = self._get_logits(input_ids_temp, attention_mask)
        mask_logits_corr = logits_corrector[0, mask_positions]
        mask_logits_corr = self._process_logits(
            mask_logits_corr, 
            self.temperature, 
            self.top_k
        )
        
        probs_corr = F.softmax(mask_logits_corr, dim=-1)
        
        # ===================================================================
        # Heun Combination: 두 예측의 가중 평균
        # ===================================================================
        # 확률 분포를 결합 (Heun의 가중 평균)
        combined_probs = (1 - self.heun_weight) * probs_pred + self.heun_weight * probs_corr
        
        # 결합된 확률에서 최종 토큰 샘플링
        sampled_tokens_final = torch.multinomial(combined_probs, num_samples=1).squeeze(-1)
        confidences_final = combined_probs.gather(1, sampled_tokens_final.unsqueeze(-1)).squeeze(-1)
        
        # ===================================================================
        # 토큰 선택 전략
        # ===================================================================
        if self.strategy == "confidence":
            _, top_indices = torch.topk(
                confidences_final, 
                min(tokens_per_step, len(confidences_final))
            )
        elif self.strategy == "random":
            perm = torch.randperm(len(confidences_final), device=self.device)
            top_indices = perm[:tokens_per_step]
        else:  # sequential
            top_indices = torch.arange(
                min(tokens_per_step, len(confidences_final)), 
                device=self.device
            )
        
        # 토큰 배치
        selected_positions = mask_positions[top_indices]
        selected_tokens = sampled_tokens_final[top_indices]
        input_ids[0, selected_positions] = selected_tokens
        
        if verbose:
            print(f"    Predictor confidence: {confidences_pred.mean():.3f}")
            print(f"    Corrector influence: {self.heun_weight}")
            print(f"    Final confidence: {confidences_final.mean():.3f}")
        
        return input_ids, len(top_indices)
    
    def generate(
        self, 
        question: str, 
        max_answer_len: int = 100,
        verbose: bool = False
    ) -> str:
        """질문에 대한 답변 생성 (Heun method 사용)"""
        self.model.eval()
        
        # 질문 토큰화 (학습과 동일한 형식)
        q_tokens = self.tokenizer.encode(question, add_special_tokens=False)[:Q_MAX_LEN]
        
        # 초기 시퀀스: [CLS] Q [SEP] [MASK] * max_answer_len
        input_ids = [CLS_ID] + q_tokens + [SEP_ID] + [MASK_ID] * max_answer_len
        input_ids = input_ids[:MAX_LEN]
        
        answer_start = len(q_tokens) + 2  # [CLS] + Q + [SEP] 다음
        answer_end = len(input_ids)
        answer_len = answer_end - answer_start
        
        input_ids = torch.tensor([input_ids], device=self.device)
        attention_mask = torch.ones_like(input_ids)
        
        if verbose:
            print(f"  답변 영역: [{answer_start}:{answer_end}] ({answer_len} tokens)")
            print(f"  Heun weight: {self.heun_weight}")
        
        # Iterative denoising with Heun method
        for step in range(self.num_steps):
            # 답변 영역의 마스크 위치 찾기
            mask_positions = (input_ids[0, answer_start:answer_end] == MASK_ID).nonzero(as_tuple=True)[0]
            mask_positions = mask_positions + answer_start
            
            if len(mask_positions) == 0:
                if verbose:
                    print(f"  Step {step+1}/{self.num_steps}: 모든 토큰 생성 완료!")
                break
            
            # 이번 스텝에서 unmask할 개수
            remaining_steps = self.num_steps - step
            tokens_per_step = max(1, len(mask_positions) // remaining_steps)
            
            # Heun step 실행
            input_ids, unmasked = self._heun_step(
                input_ids,
                attention_mask,
                mask_positions,
                tokens_per_step,
                verbose=verbose
            )
            
            if verbose:
                current = self.tokenizer.decode(
                    input_ids[0, answer_start:answer_end], 
                    skip_special_tokens=True
                )
                mask_count = (input_ids[0, answer_start:answer_end] == MASK_ID).sum().item()
                print(f"  Step {step+1}/{self.num_steps} (남은 MASK: {mask_count}, 생성: {unmasked}): {current[:60]}...")
        
        # 최종 답변 추출
        answer_tokens = input_ids[0, answer_start:answer_end]
        
        # [MASK]와 [PAD] 제거
        valid_mask = (answer_tokens != MASK_ID) & (answer_tokens != PAD_ID)
        answer_tokens = answer_tokens[valid_mask]
        
        answer = self.tokenizer.decode(answer_tokens, skip_special_tokens=True)
        return answer.strip()


def main():
    print("\n" + "=" * 60)
    print("💬 Heun Diffusion Chat (종료: 'quit' 또는 Ctrl+C)")
    print("=" * 60)
    
    # 기본 설정
    config = {
        "steps": 30,
        "temp": 0.8,
        "top_k": 20,
        "heun_weight": 0.5,  # Heun corrector 가중치
        "max_len": 80,
        "verbose": False
    }
    
    generator = HeunDiffusionGenerator(
        model=model,
        tokenizer=tokenizer,
        num_steps=config["steps"],
        temperature=config["temp"],
        top_k=config["top_k"],
        heun_weight=config["heun_weight"],
        strategy="confidence"
    )
    
    print("\n💡 Heun Method 설명:")
    print("   - Predictor: 현재 상태에서 토큰 예측")
    print("   - Corrector: 예측된 토큰으로 다시 예측")
    print("   - Final: 두 예측을 가중 평균하여 최종 결정")
    print(f"   - Weight: {config['heun_weight']} (0=Predictor만, 1=Corrector만)")
    
    while True:
        try:
            print(f"\n[Steps:{config['steps']}|Temp:{config['temp']}|TopK:{config['top_k']}|Heun:{config['heun_weight']}]")
            q = input("질문: ").strip()
            
            if q.lower() in ['quit', '종료', 'exit']:
                print("👋 종료합니다.")
                break
            
            if not q:
                continue
            
            # 설정 변경
            if q == "설정":
                try:
                    s = input("  Steps (현재 {}): ".format(config['steps']))
                    t = input("  Temp (현재 {}): ".format(config['temp']))
                    k = input("  TopK (현재 {}): ".format(config['top_k']))
                    h = input("  Heun Weight (현재 {}): ".format(config['heun_weight']))
                    v = input("  Verbose [y/n] (현재 {}): ".format(config['verbose']))
                    
                    if s: config['steps'] = int(s)
                    if t: config['temp'] = float(t)
                    if k: config['top_k'] = int(k)
                    if h: config['heun_weight'] = float(h)
                    if v.lower() == 'y': config['verbose'] = True
                    elif v.lower() == 'n': config['verbose'] = False
                    
                    # Generator 재생성
                    generator = HeunDiffusionGenerator(
                        model=model,
                        tokenizer=tokenizer,
                        num_steps=config["steps"],
                        temperature=config["temp"],
                        top_k=config["top_k"],
                        heun_weight=config["heun_weight"],
                        strategy="confidence"
                    )
                    print("  ✅ 설정 변경 완료")
                except Exception as e:
                    print(f"  ❌ 설정 오류: {e}")
                continue
            
            # 답변 생성
            print("💭 생성 중...", end="\r" if not config['verbose'] else "\n")
            answer = generator.generate(
                q, 
                max_answer_len=config['max_len'],
                verbose=config['verbose']
            )
            print(f"답변: {answer}")
            
        except KeyboardInterrupt:
            print("\n👋 종료합니다.")
            break
        except Exception as e:
            print(f"❌ 오류: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()