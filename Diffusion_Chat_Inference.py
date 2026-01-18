#!/usr/bin/env python3

import torch
import torch.nn.functional as F
import math
from transformers import AutoTokenizer, AutoModelForMaskedLM

# ============================================================================
# 설정
# ============================================================================
device = "cuda" if torch.cuda.is_available() else "cpu"

# 학습된 모델 경로 (학습 코드의 저장 경로와 일치)
MODEL_PATH = "./diffusion-chat-final"  # 또는 checkpoint 경로
BASE_MODEL_ID = "kakaobank/kf-deberta-base"

# 학습 시 사용한 설정과 동일하게
MAX_LEN = 256
Q_MAX_LEN = 100
A_MAX_LEN = MAX_LEN - Q_MAX_LEN - 3

print(f"🚀 Device: {device}")
print(f"📦 Loading Model from {MODEL_PATH}...")

try:
    model = AutoModelForMaskedLM.from_pretrained(MODEL_PATH).to(device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    print("✅ 학습된 모델 로드 성공!")
except Exception as e:
    print(f"⚠️ 모델 로드 실패: {e}")
    print("   체크포인트에서 로드 시도...")
    
    # 체크포인트 경로들 시도
    checkpoint_paths = [
        "./diffusion-chat-model/checkpoint-2000",
        "./diffusion-chat-model",
        "./diffusion-chat-interrupted",
    ]
    
    loaded = False
    for path in checkpoint_paths:
        try:
            model = AutoModelForMaskedLM.from_pretrained(path).to(device)
            tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
            print(f"✅ 로드 성공: {path}")
            loaded = True
            break
        except:
            continue
    
    if not loaded:
        print("❌ 학습된 모델을 찾을 수 없습니다. 먼저 학습을 실행해주세요.")
        exit(1)

model.eval()

# Special token IDs
MASK_ID = tokenizer.mask_token_id
PAD_ID = tokenizer.pad_token_id
CLS_ID = tokenizer.cls_token_id
SEP_ID = tokenizer.sep_token_id

print(f"   MASK: {MASK_ID}, PAD: {PAD_ID}, CLS: {CLS_ID}, SEP: {SEP_ID}")


class DiffusionChatGenerator:
    """
    학습 코드와 동일한 형식의 Diffusion 생성기
    
    형식: [CLS] <question> [SEP] <answer> [PAD...]
    """
    
    def __init__(
        self, 
        model, 
        tokenizer, 
        num_steps: int = 15,
        temperature: float = 0.8,
        top_k: int = 50,
        strategy: str = "confidence"
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.num_steps = num_steps
        self.temperature = temperature
        self.top_k = top_k
        self.strategy = strategy
        self.device = next(model.parameters()).device
    
    def generate(
        self, 
        question: str, 
        max_answer_len: int = 100,
        verbose: bool = False
    ) -> str:
        """질문에 대한 답변 생성"""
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
        
        # Iterative denoising
        for step in range(self.num_steps):
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
            
            # 답변 영역의 마스크 위치 찾기
            mask_positions = (input_ids[0, answer_start:answer_end] == MASK_ID).nonzero(as_tuple=True)[0]
            mask_positions = mask_positions + answer_start
            
            if len(mask_positions) == 0:
                break
            
            # 이번 스텝에서 unmask할 개수
            remaining_steps = self.num_steps - step
            tokens_per_step = max(1, len(mask_positions) // remaining_steps)
            
            # 각 마스크 위치의 logits
            mask_logits = logits[0, mask_positions]
            
            # Temperature 적용
            mask_logits = mask_logits / self.temperature
            
            # Top-k filtering
            if self.top_k > 0:
                top_k_values, _ = torch.topk(mask_logits, min(self.top_k, mask_logits.size(-1)), dim=-1)
                threshold = top_k_values[:, -1].unsqueeze(-1)
                mask_logits = torch.where(mask_logits < threshold, float('-inf'), mask_logits)
            
            # Softmax & 샘플링
            probs = F.softmax(mask_logits, dim=-1)
            sampled_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)
            
            # Confidence
            confidences = probs.gather(1, sampled_tokens.unsqueeze(-1)).squeeze(-1)
            
            # Unmask할 위치 선택
            if self.strategy == "confidence":
                _, top_indices = torch.topk(confidences, min(tokens_per_step, len(confidences)))
            elif self.strategy == "random":
                perm = torch.randperm(len(confidences), device=self.device)
                top_indices = perm[:tokens_per_step]
            else:
                top_indices = torch.arange(min(tokens_per_step, len(confidences)), device=self.device)
            
            # 토큰 배치
            selected_positions = mask_positions[top_indices]
            selected_tokens = sampled_tokens[top_indices]
            input_ids[0, selected_positions] = selected_tokens
            
            if verbose:
                current = self.tokenizer.decode(input_ids[0, answer_start:answer_end], skip_special_tokens=True)
                mask_count = (input_ids[0, answer_start:answer_end] == MASK_ID).sum().item()
                print(f"  Step {step+1}/{self.num_steps} (남은 MASK: {mask_count}): {current[:50]}...")
        
        # 최종 답변 추출
        answer_tokens = input_ids[0, answer_start:answer_end]
        
        # [MASK]와 [PAD] 제거
        valid_mask = (answer_tokens != MASK_ID) & (answer_tokens != PAD_ID)
        answer_tokens = answer_tokens[valid_mask]
        
        answer = self.tokenizer.decode(answer_tokens, skip_special_tokens=True)
        return answer.strip()


def main():
    print("\n" + "=" * 60)
    print("💬 Diffusion Chat (종료: 'quit' 또는 Ctrl+C)")
    print("=" * 60)
    
    # 기본 설정
    config = {
        "steps": 30,
        "temp": 0.8,
        "top_k": 20,
        "max_len": 80,
        "verbose": False
    }
    
    generator = DiffusionChatGenerator(
        model=model,
        tokenizer=tokenizer,
        num_steps=config["steps"],
        temperature=config["temp"],
        top_k=config["top_k"],
        strategy="confidence"
    )
    
    while True:
        try:
            print(f"\n[Steps:{config['steps']}|Temp:{config['temp']}|TopK:{config['top_k']}]")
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
                    v = input("  Verbose [y/n] (현재 {}): ".format(config['verbose']))
                    
                    if s: config['steps'] = int(s)
                    if t: config['temp'] = float(t)
                    if k: config['top_k'] = int(k)
                    if v.lower() == 'y': config['verbose'] = True
                    elif v.lower() == 'n': config['verbose'] = False
                    
                    # Generator 재생성
                    generator = DiffusionChatGenerator(
                        model=model,
                        tokenizer=tokenizer,
                        num_steps=config["steps"],
                        temperature=config["temp"],
                        top_k=config["top_k"],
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


if __name__ == "__main__":
    main()