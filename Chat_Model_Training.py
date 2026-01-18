#!/usr/bin/env python3

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    PreTrainedTokenizerBase
)
from datasets import load_dataset, concatenate_datasets, Dataset
import matplotlib.pyplot as plt
from huggingface_hub import login
from tqdm import tqdm

# ============================================================================
# 0. 초기 설정
# ============================================================================
HF_TOKEN = ""
try:
    login(token=HF_TOKEN)
    print("✅ Hugging Face 로그인 성공")
except:
    print("⚠️ 로그인 실패: 토큰을 확인해주세요.")

num_proc = min(os.cpu_count() if os.cpu_count() else 4, 16)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Device: {device} | CPU Cores: {num_proc}")

# ============================================================================
# 1. Diffusion 관련 유틸리티 함수들
# ============================================================================

def cosine_schedule(t: torch.Tensor, s: float = 0.008) -> torch.Tensor:
    """
    Cosine noise schedule for masking ratio.
    Returns alpha_t (probability of keeping token unmasked)
    
    Args:
        t: timestep in [0, 1], where 0 = clean, 1 = fully masked
        s: small offset to prevent singularity
    """
    # alpha_t = cos^2((t + s) / (1 + s) * pi/2)
    return torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2


def get_mask_ratio_from_timestep(t: torch.Tensor, schedule: str = "cosine") -> torch.Tensor:
    """
    Get masking ratio from timestep.
    
    Args:
        t: timestep in [0, 1]
        schedule: "cosine" or "linear"
    """
    if schedule == "cosine":
        alpha_t = cosine_schedule(t)
        return 1.0 - alpha_t  # mask_ratio = 1 - alpha
    else:  # linear
        return t


def sample_timesteps(batch_size: int, strategy: str = "uniform") -> torch.Tensor:
    """
    Sample timesteps for training.
    
    Args:
        batch_size: number of samples
        strategy: "uniform", "importance", or "low_discrepancy"
    """
    if strategy == "uniform":
        return torch.rand(batch_size)
    elif strategy == "importance":
        # Importance sampling: more samples near t=1 (harder cases)
        u = torch.rand(batch_size)
        return u ** 0.5  # bias towards higher t
    elif strategy == "low_discrepancy":
        # Low discrepancy sequence for better coverage
        base = torch.rand(1).item()
        return (base + torch.arange(batch_size) / batch_size) % 1.0
    else:
        return torch.rand(batch_size)


# ============================================================================
# 2. 모델 로드
# ============================================================================
BASE_MODEL_ID = "kakaobank/kf-deberta-base"

model = AutoModelForMaskedLM.from_pretrained(BASE_MODEL_ID).to(device)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)

# Special token IDs
MASK_ID = tokenizer.mask_token_id
PAD_ID = tokenizer.pad_token_id
CLS_ID = tokenizer.cls_token_id
SEP_ID = tokenizer.sep_token_id

print(f"   MASK: {MASK_ID}, PAD: {PAD_ID}, CLS: {CLS_ID}, SEP: {SEP_ID}")

# ============================================================================
# 3. 채팅 데이터셋 로드
# ============================================================================

def safe_load_and_map(dataset_name, split, map_func, subset=None, max_samples=None):
    """안전한 데이터셋 로더 - 컬럼 확인 포함"""
    try:
        print(f"  🔄 Loading {dataset_name}...", end=" ", flush=True)
        
        if subset:
            ds = load_dataset(dataset_name, subset, split=split)
        else:
            ds = load_dataset(dataset_name, split=split)
        
        # 컬럼명 출력 (디버깅용)
        cols = ds.column_names
        print(f"(cols: {cols})", end=" ", flush=True)
        
        ds = ds.map(
            map_func,
            remove_columns=ds.column_names,
            num_proc=num_proc,
        )
        
        ds = ds.filter(
            lambda x: x.get('q') and x.get('a') and len(str(x['q']).strip()) > 5 and len(str(x['a']).strip()) > 5,
            num_proc=num_proc
        )
        
        if max_samples and len(ds) > max_samples:
            ds = ds.shuffle(seed=42).select(range(max_samples))
        
        print(f"✅ {len(ds):,} samples")
        return ds if len(ds) > 0 else None
        
    except Exception as e:
        print(f"❌ Failed: {str(e)[:100]}")
        return None


print("\n" + "=" * 70)
print("📦 Loading Chat Datasets")
print("=" * 70)

chat_datasets = []

# (1) Tiny Chat - 동적 컬럼 처리 (헤더 없는 데이터셋)
def map_tiny(ex):
    # 컬럼명이 무엇이든 첫 번째=Q, 두 번째=A로 처리
    values = list(ex.values())
    if len(values) >= 2:
        return {"q": str(values[0]), "a": str(values[1])}
    return {"q": "", "a": ""}

ds = safe_load_and_map("OpenLab-NLP/tiny-singleturn-chat-ko", "train", map_tiny)
if ds: chat_datasets.append(ds)

# (2) KoLLM 
def map_kollm(ex):
    q, a = "", ""
    for msg in ex.get('conversations', []):
        if msg.get('from') == 'human':
            q = msg.get('value', '')
        elif msg.get('from') == 'gpt':
            a = msg.get('value', '')
    return {"q": str(q), "a": str(a)}

ds = safe_load_and_map("davidkim205/kollm-converations", "train", map_kollm)
if ds: chat_datasets.append(ds)

# (3) HH-RLHF-KO (MIT 라이선스, 상업용 안전)
def map_hh_rlhf_ko(ex):
    q = str(ex.get('instruction', '') or '')
    
    chosen = ex.get('chosen', '')
    a = ''
    
    # dict/list 형식 처리
    if isinstance(chosen, dict):
        a = str(chosen.get('content', '') or chosen.get('value', '') or '')
    elif isinstance(chosen, list):
        # 마지막 assistant 메시지 추출
        for msg in reversed(chosen):
            if isinstance(msg, dict) and msg.get('role') in ['assistant', 'bot', 'gpt']:
                a = str(msg.get('content', '') or msg.get('value', '') or '')
                break
    elif isinstance(chosen, str):
        if '\n\nAssistant:' in chosen:
            parts = chosen.split('\n\nAssistant:')
            a = parts[-1].strip()
        else:
            a = chosen.strip()
    
    return {"q": q, "a": str(a)}

ds = safe_load_and_map("heegyu/hh-rlhf-ko", "train", map_hh_rlhf_ko)
if ds: chat_datasets.append(ds)

# (4) KULLM v2
def map_kullm(ex):
    return {"q": str(ex.get('instruction', '')), "a": str(ex.get('output', ''))}

ds = safe_load_and_map("nlpai-lab/kullm-v2", "train", map_kullm)
if ds: chat_datasets.append(ds)

# (5) OIG Chip2 - user_translated/chip2_translated 사용
def map_oig(ex):
    return {
        "q": str(ex.get('user_translated', '')),
        "a": str(ex.get('chip2_translated', ''))
    }

ds = safe_load_and_map("heegyu/OIG-small-chip2-ko", "train", map_oig)
if ds: chat_datasets.append(ds)

# (6) Orca DPO
def map_orca(ex):
    return {"q": str(ex.get('question', '')), "a": str(ex.get('chosen', ''))}

ds = safe_load_and_map("AIdenU/orca_dpo_data_ko", "train", map_orca)
if ds: chat_datasets.append(ds)




# ============================================================================
# 4. 데이터셋 통합 및 전처리
# ============================================================================
if not chat_datasets:
    print("❌ No chat datasets loaded! Exiting...")
    exit(1)

print("\n" + "=" * 70)
print("🔧 Dataset Integration and Preprocessing")
print("=" * 70)

full_chat_dataset = concatenate_datasets(chat_datasets)
print(f"📊 Total samples before shuffle: {len(full_chat_dataset):,}")

full_chat_dataset = full_chat_dataset.shuffle(seed=42)
print(f"🔀 Shuffled: {len(full_chat_dataset):,} samples")

# ============================================================================
# 5. Diffusion-aware 토큰화
# ============================================================================
MAX_LEN = 256
Q_MAX_LEN = 100  # 질문 최대 길이
A_MAX_LEN = MAX_LEN - Q_MAX_LEN - 3  # [CLS] Q [SEP] A 형식

def preprocess_chat_diffusion(examples):
    """
    Diffusion 훈련을 위한 전처리.
    
    Format: [CLS] <question> [SEP] <answer> [PAD...]
    
    저장 정보:
    - input_ids: 토큰 ID
    - attention_mask: 어텐션 마스크
    - answer_start_idx: 답변 시작 위치 (SEP 다음)
    - answer_end_idx: 답변 끝 위치 (PAD 시작 전)
    """
    batch_input_ids = []
    batch_attention_mask = []
    batch_answer_start = []
    batch_answer_end = []
    
    for q, a in zip(examples['q'], examples['a']):
        # 질문 토큰화
        q_tokens = tokenizer.encode(q, add_special_tokens=False, truncation=True, max_length=Q_MAX_LEN)
        
        # 답변 토큰화
        a_tokens = tokenizer.encode(a, add_special_tokens=False, truncation=True, max_length=A_MAX_LEN)
        
        # [CLS] Q [SEP] A 형식으로 조합
        input_ids = [CLS_ID] + q_tokens + [SEP_ID] + a_tokens
        
        # 답변 시작/끝 위치 기록
        answer_start = len(q_tokens) + 2  # [CLS] + Q + [SEP] 다음
        answer_end = len(input_ids)  # 현재 끝 위치
        
        # 패딩
        attention_mask = [1] * len(input_ids)
        
        if len(input_ids) < MAX_LEN:
            padding_len = MAX_LEN - len(input_ids)
            input_ids = input_ids + [PAD_ID] * padding_len
            attention_mask = attention_mask + [0] * padding_len
        else:
            input_ids = input_ids[:MAX_LEN]
            attention_mask = attention_mask[:MAX_LEN]
            answer_end = min(answer_end, MAX_LEN)
        
        batch_input_ids.append(input_ids)
        batch_attention_mask.append(attention_mask)
        batch_answer_start.append(answer_start)
        batch_answer_end.append(answer_end)
    
    return {
        "input_ids": batch_input_ids,
        "attention_mask": batch_attention_mask,
        "answer_start_idx": batch_answer_start,
        "answer_end_idx": batch_answer_end,
    }


print("🚀 Tokenizing chat data for diffusion training...")
tokenized_chat = full_chat_dataset.map(
    preprocess_chat_diffusion,
    batched=True,
    remove_columns=["q", "a"],
    num_proc=num_proc,
    desc="Tokenizing"
)
tokenized_chat.set_format("torch")

print(f"✅ Tokenization complete: {len(tokenized_chat):,} samples")

# 샘플 확인
sample = tokenized_chat[0]
print(f"\n📋 Sample check:")
print(f"   Input shape: {sample['input_ids'].shape}")
print(f"   Answer range: [{sample['answer_start_idx']} : {sample['answer_end_idx']}]")
decoded = tokenizer.decode(sample['input_ids'][:sample['answer_end_idx']])
print(f"   Decoded: {decoded[:100]}...")

# ============================================================================
# 6. Diffusion Data Collator (핵심!)
# ============================================================================
@dataclass
class DiffusionChatCollator:
    """
    Diffusion 기반 채팅 모델 훈련을 위한 Data Collator.
    
    핵심 아이디어:
    1. 질문(Q)은 항상 그대로 유지 (condition)
    2. 답변(A)만 마스킹 (generation target)
    3. 마스킹 비율 t ~ U[0, 1] 또는 importance sampling
    4. Loss는 마스킹된 토큰에만 적용
    5. Loss weighting: 높은 t에서 더 큰 가중치
    """
    tokenizer: PreTrainedTokenizerBase
    noise_schedule: str = "cosine"  # "cosine" or "linear"
    timestep_sampling: str = "uniform"  # "uniform", "importance", "low_discrepancy"
    min_mask_ratio: float = 0.0  # 최소 마스킹 비율
    max_mask_ratio: float = 1.0  # 최대 마스킹 비율
    
    def __call__(self, examples: List[Dict]) -> Dict[str, torch.Tensor]:
        batch_size = len(examples)
        
        # 배치 데이터 추출
        input_ids = torch.stack([ex['input_ids'] for ex in examples])
        attention_mask = torch.stack([ex['attention_mask'] for ex in examples])
        answer_starts = torch.tensor([ex['answer_start_idx'] for ex in examples])
        answer_ends = torch.tensor([ex['answer_end_idx'] for ex in examples])
        
        # 원본 저장 (labels용)
        original_ids = input_ids.clone()
        
        # timestep 샘플링
        timesteps = sample_timesteps(batch_size, self.timestep_sampling)
        
        # 마스킹 비율 계산
        mask_ratios = get_mask_ratio_from_timestep(timesteps, self.noise_schedule)
        
        # 범위 제한
        mask_ratios = mask_ratios * (self.max_mask_ratio - self.min_mask_ratio) + self.min_mask_ratio
        
        # Labels 초기화 (-100 = ignore)
        labels = torch.full_like(input_ids, -100)
        
        # 각 샘플별로 마스킹 적용
        for i in range(batch_size):
            start_idx = answer_starts[i].item()
            end_idx = answer_ends[i].item()
            answer_len = end_idx - start_idx
            
            if answer_len <= 0:
                continue
            
            mask_ratio = mask_ratios[i].item()
            num_to_mask = max(1, int(answer_len * mask_ratio))  # 최소 1개는 마스킹
            
            # 답변 영역 내에서 랜덤하게 마스킹할 위치 선택
            answer_indices = torch.arange(start_idx, end_idx)
            
            # 랜덤 셔플 후 num_to_mask개 선택
            perm = torch.randperm(answer_len)
            mask_indices = answer_indices[perm[:num_to_mask]]
            
            # 마스킹 적용
            input_ids[i, mask_indices] = self.tokenizer.mask_token_id
            
            # Labels 설정 (마스킹된 위치만 원본 값으로)
            labels[i, mask_indices] = original_ids[i, mask_indices]
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "timesteps": timesteps,  # 디버깅/분석용
            "mask_ratios": mask_ratios,  # 디버깅/분석용
        }


# ============================================================================
# 7. Custom Trainer with Loss Weighting
# ============================================================================
class DiffusionTrainer(Trainer):
    """
    Diffusion 훈련을 위한 커스텀 Trainer.
    
    Loss weighting 옵션:
    - None: 균등 가중치
    - "linear": 마스킹 비율에 비례
    - "sqrt": 마스킹 비율의 제곱근에 비례
    - "snr": Signal-to-Noise Ratio 기반
    """
    
    def __init__(self, *args, loss_weighting: str = "linear", **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_weighting = loss_weighting
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # timesteps와 mask_ratios 추출 (collator에서 전달)
        timesteps = inputs.pop("timesteps", None)
        mask_ratios = inputs.pop("mask_ratios", None)
        
        # Forward pass
        outputs = model(**inputs)
        
        # 기본 loss (Cross Entropy, reduction='mean')
        loss = outputs.loss
        
        # Loss weighting 적용 (배치 레벨)
        if self.loss_weighting and mask_ratios is not None:
            mask_ratios = mask_ratios.to(loss.device)
            
            if self.loss_weighting == "linear":
                # 높은 마스킹 비율에 더 큰 가중치
                weight = mask_ratios.mean() + 0.1  # offset to avoid near-zero
            elif self.loss_weighting == "sqrt":
                weight = torch.sqrt(mask_ratios.mean()) + 0.1
            elif self.loss_weighting == "snr":
                # SNR-based: weight = 1 / (1 - mask_ratio + eps)
                weight = 1.0 / (1.0 - mask_ratios.mean() + 0.1)
            else:
                weight = 1.0
            
            loss = loss * weight
        
        return (loss, outputs) if return_outputs else loss


# ============================================================================
# 8. 학습 모니터링 콜백
# ============================================================================
class DiffusionPlotCallback(TrainerCallback):
    def __init__(self):
        self.steps = []
        self.losses = []
        self.lrs = []
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            if 'loss' in logs:
                self.steps.append(state.global_step)
                self.losses.append(logs['loss'])
            if 'learning_rate' in logs:
                self.lrs.append(logs['learning_rate'])
            
            self._plot(args, state)
    
    def on_train_end(self, args, state, control, **kwargs):
        self._plot(args, state)
    
    def _plot(self, args, state):
        if not self.steps:
            return
        
        min_len = min(len(self.steps), len(self.losses), len(self.lrs) if self.lrs else len(self.losses))
        if min_len == 0:
            return
        
        steps = self.steps[:min_len]
        losses = self.losses[:min_len]
        lrs = self.lrs[:min_len] if self.lrs else [0] * min_len
        
        plt.style.use('ggplot')
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Loss
        axes[0].plot(steps, losses, 'r-', linewidth=2, label='Training Loss')
        axes[0].set_title('Diffusion Training Loss', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Steps')
        axes[0].set_ylabel('Loss')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        # Learning Rate
        axes[1].plot(steps, lrs, 'b-', linewidth=2, label='Learning Rate')
        axes[1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Steps')
        axes[1].set_ylabel('LR')
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        
        plt.suptitle(f'Diffusion Chat Model Training (Step: {steps[-1]})', fontsize=16)
        plt.tight_layout()
        
        os.makedirs(args.output_dir, exist_ok=True)
        save_path = os.path.join(args.output_dir, "training_metrics.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()


# ============================================================================
# 9. Inference: Iterative Denoising
# ============================================================================
class DiffusionChatGenerator:
    """
    Diffusion 기반 채팅 응답 생성기.
    
    생성 과정:
    1. 답변 영역을 전체 [MASK]로 초기화
    2. 여러 스텝에 걸쳐 점진적으로 unmask
    3. 각 스텝에서 confidence 기반으로 토큰 선택
    """
    
    def __init__(
        self, 
        model, 
        tokenizer, 
        num_steps: int = 10,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        strategy: str = "confidence"  # "confidence", "random", "linear"
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.num_steps = num_steps
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.strategy = strategy
        self.device = next(model.parameters()).device
    
    def generate(
        self, 
        question: str, 
        max_answer_len: int = 100,
        verbose: bool = False
    ) -> str:
        """
        질문에 대한 답변 생성.
        """
        self.model.eval()
        
        # 질문 토큰화
        q_tokens = self.tokenizer.encode(question, add_special_tokens=False)[:Q_MAX_LEN]
        
        # 초기 시퀀스: [CLS] Q [SEP] [MASK] * max_answer_len
        input_ids = [CLS_ID] + q_tokens + [SEP_ID] + [MASK_ID] * max_answer_len
        input_ids = input_ids[:MAX_LEN]
        
        answer_start = len(q_tokens) + 2
        answer_end = len(input_ids)
        answer_len = answer_end - answer_start
        
        input_ids = torch.tensor([input_ids], device=self.device)
        attention_mask = torch.ones_like(input_ids)
        
        # Iterative denoising
        for step in range(self.num_steps):
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits  # [1, seq_len, vocab_size]
            
            # 답변 영역의 마스크 위치 찾기
            mask_positions = (input_ids[0, answer_start:answer_end] == MASK_ID).nonzero(as_tuple=True)[0]
            mask_positions = mask_positions + answer_start  # 전체 시퀀스 기준 위치
            
            if len(mask_positions) == 0:
                break  # 모든 토큰이 생성됨
            
            # 이번 스텝에서 unmask할 개수 결정
            remaining_steps = self.num_steps - step
            tokens_per_step = max(1, len(mask_positions) // remaining_steps)
            
            # 각 마스크 위치의 confidence 계산
            mask_logits = logits[0, mask_positions]  # [num_masks, vocab_size]
            
            # Temperature 적용
            mask_logits = mask_logits / self.temperature
            
            # Top-k filtering
            if self.top_k > 0:
                top_k_values, _ = torch.topk(mask_logits, self.top_k, dim=-1)
                threshold = top_k_values[:, -1].unsqueeze(-1)
                mask_logits = torch.where(mask_logits < threshold, float('-inf'), mask_logits)
            
            # Softmax
            probs = F.softmax(mask_logits, dim=-1)
            
            # 토큰 샘플링
            sampled_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)
            
            # Confidence 계산 (샘플링된 토큰의 확률)
            confidences = probs.gather(1, sampled_tokens.unsqueeze(-1)).squeeze(-1)
            
            # Unmask할 위치 선택
            if self.strategy == "confidence":
                # Confidence 높은 순서로 선택
                _, top_indices = torch.topk(confidences, min(tokens_per_step, len(confidences)))
            elif self.strategy == "random":
                # 랜덤하게 선택
                perm = torch.randperm(len(confidences), device=self.device)
                top_indices = perm[:tokens_per_step]
            else:  # linear
                # 앞에서부터 순차적으로
                top_indices = torch.arange(min(tokens_per_step, len(confidences)), device=self.device)
            
            # 선택된 위치에 토큰 배치
            selected_positions = mask_positions[top_indices]
            selected_tokens = sampled_tokens[top_indices]
            
            input_ids[0, selected_positions] = selected_tokens
            
            if verbose:
                current_answer = self.tokenizer.decode(input_ids[0, answer_start:answer_end])
                print(f"Step {step + 1}/{self.num_steps}: {current_answer}")
        
        # 최종 답변 추출
        answer_tokens = input_ids[0, answer_start:answer_end]
        
        # [MASK]와 [PAD] 제거
        valid_mask = (answer_tokens != MASK_ID) & (answer_tokens != PAD_ID)
        answer_tokens = answer_tokens[valid_mask]
        
        answer = self.tokenizer.decode(answer_tokens, skip_special_tokens=True)
        
        return answer.strip()
    
    def generate_batch(
        self, 
        questions: List[str], 
        max_answer_len: int = 100
    ) -> List[str]:
        """
        배치 생성 (효율성을 위해)
        """
        return [self.generate(q, max_answer_len) for q in questions]


# ============================================================================
# 10. 학습 설정 및 실행
# ============================================================================
print("\n" + "=" * 70)
print("⚙️ Diffusion Training Configuration")
print("=" * 70)

# Collator 설정
collator = DiffusionChatCollator(
    tokenizer=tokenizer,
    noise_schedule="cosine",  # cosine이 linear보다 안정적
    timestep_sampling="uniform",  # "importance"로 바꾸면 어려운 케이스에 집중
    min_mask_ratio=0.1,  # 최소 10% 마스킹
    max_mask_ratio=1.0,  # 최대 100% 마스킹
)

# 배치 사이즈 설정
batch_size = 64

print(f"  - Batch Size: {batch_size}")
print(f"  - Device: {device}")
print(f"  - Total Samples: {len(tokenized_chat):,}")
print(f"  - Noise Schedule: cosine")
print(f"  - Loss Weighting: linear")

# Training Arguments
training_args = TrainingArguments(
    output_dir="./diffusion-chat-model",
    overwrite_output_dir=True,
    
    # 에폭 & 배치
    num_train_epochs=3,
    per_device_train_batch_size=batch_size,
    
    # Learning Rate
    learning_rate=5e-5,  # Diffusion은 약간 높은 LR이 좋음
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,  # 10% warmup
    
    # 저장 & 로깅
    save_steps=2000,
    logging_steps=100,
    save_total_limit=5,
    
    # 최적화
    fp16=True,
    gradient_accumulation_steps=2,  # effective batch = batch_size * 2
    dataloader_num_workers=4,
    dataloader_pin_memory=True,
    
    # 기타
    report_to="none",
    remove_unused_columns=False,  # timesteps, mask_ratios 유지
)

# Trainer 생성
trainer = DiffusionTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_chat,
    data_collator=collator,
    callbacks=[DiffusionPlotCallback()],
    loss_weighting="linear",  # 높은 마스킹 비율에 더 큰 가중치
)

print("\n🚀 Starting Diffusion Training...")
print("=" * 70)

try:
    trainer.train()
    print("\n✅ Training completed successfully!")
    
    # 모델 저장
    final_model_path = "./diffusion-chat-final"
    trainer.save_model(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    print(f"✅ Model saved to {final_model_path}")
    
    # 생성기 테스트
    print("\n" + "=" * 70)
    print("🧪 Testing Generation")
    print("=" * 70)
    
    generator = DiffusionChatGenerator(
        model=model,
        tokenizer=tokenizer,
        num_steps=15,
        temperature=0.8,
        top_k=50,
        strategy="confidence"
    )
    
    test_questions = [
        "오늘 날씨 어때?",
        "인공지능이란 무엇인가요?",
        "파이썬을 배우려면 어떻게 해야 하나요?",
    ]
    
    for q in test_questions:
        print(f"\n❓ Q: {q}")
        answer = generator.generate(q, max_answer_len=80, verbose=False)
        print(f"💬 A: {answer}")
    
except KeyboardInterrupt:
    print("\n⚠️ Training interrupted by user")
    trainer.save_model("./diffusion-chat-interrupted")
    tokenizer.save_pretrained("./diffusion-chat-interrupted")
    
except Exception as e:
    print(f"\n❌ Training failed: {str(e)}")
    import traceback
    traceback.print_exc()

# 메모리 정리
torch.cuda.empty_cache()

print("\n" + "=" * 70)
print("✨ Diffusion Chat Training Complete!")
print("=" * 70)
print(f"📁 Final model: ./diffusion-chat-final")
print("💡 Use DiffusionChatGenerator for inference")