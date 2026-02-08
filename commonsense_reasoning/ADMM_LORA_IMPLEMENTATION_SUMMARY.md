# ADMM-LoRA Global Fisher 구현 요약

이 문서는 `DoRA/commonsense_reasoning` 디렉토리에 ADMM-LoRA (Alternating Direction Method of Multipliers with LoRA) 및 global Fisher saliency 기반 프루닝 기능을 LLaMA 파인튜닝 프로세스에 통합하기 위해 구현된 내용을 정리합니다.

## 1. 목표

`poc` 디렉토리의 ADMM-LoRA 구현 로직을 `DoRA/commonsense_reasoning` 디렉토리의 LLaMA 모델 파인튜닝 워크플로우에 통합하여, LLaMA 모델에 대한 ADMM 기반 LoRA 프루닝 학습을 가능하게 합니다.

## 2. 주요 구현 내용 및 변경 파일

### 2.1. ADMM 핵심 컴포넌트 (`DoRA/commonsense_reasoning/`)

*   **`admm.py` (새로 생성)**
    *   `poc/src/admm.py`의 핵심 ADMM 로직을 가져와 `nn.Linear` 레이어에 맞게 수정했습니다.
    *   `_calculate_importance`: `ADMMLoRALinear`의 `lora_A.weight` 및 `lora_B.weight`에 대한 중요도(Fisher, magnitude)를 계산하도록 수정되었습니다.
    *   `ADMMManager`: ADMM 프로세스(예산 관리, 구조 업데이트)를 관리하며 `ADMMLoRALinear` 인스턴스를 추적합니다.
    *   `physical_slicing`: `ADMMLoRALinear` 레이어에 맞게 프루닝된 랭크를 물리적으로 제거하도록 수정되었습니다.
    *   `admm_loss`: 기본 손실에 ADMM 페널티를 추가하는 함수입니다.

### 2.2. PEFT 라이브러리 확장 (`DoRA/commonsense_reasoning/peft/src/peft/`)

PEFT 라이브러리가 새로운 ADMM-LoRA 타입을 인식하고 처리할 수 있도록 다음 파일들이 수정되거나 생성되었습니다.

*   **`peft/src/peft/tuners/admm_lora.py` (새로 생성)**
    *   **`AdmmLoraConfig`**: ADMM-LoRA의 설정을 정의하는 `dataclass`로, `PeftType.ADMM_LORA`를 가집니다.
    *   **`AdmmLoraModel`**: 기본 모델(`transformers.PreTrainedModel`) 내의 타겟 `nn.Linear` 레이어를 `ADMMLoRALinear`로 교체하는 역할을 합니다.
    *   **`ADMMLoRALinear`**: `nn.Linear` 레이어에 LoRA 어댑터와 ADMM 프루닝을 위한 `z`(마스크), `u`(쌍대 변수) 버퍼를 통합한 커스텀 레이어입니다. `forward` 패스에서 `z` 마스크를 적용하여 프루닝 효과를 냅니다.

*   **`peft/src/peft/utils/config.py` (수정)**
    *   `PeftType` `enum`에 `ADMM_LORA` 타입이 추가되었습니다.

*   **`peft/src/peft/peft_model.py` (수정)**
    *   `PeftModel` 클래스의 `__init__` 메소드에 `peft_type`이 `ADMM_LORA`일 경우 `AdmmLoraModel`을 사용하여 모델을 래핑하도록 로직이 추가되었습니다.
    *   파일 상단에 `AdmmLoraModel` 임포트가 추가되었습니다.

*   **`peft/src/peft/mapping.py` (수정)**
    *   `AdmmLoraConfig`가 임포트되었습니다.
    *   `PEFT_TYPE_TO_CONFIG_MAPPING` 딕셔너리에 `"ADMM_LORA": AdmmLoraConfig` 매핑이 추가되었습니다.
    *   `_prepare_admm_lora_config` 함수가 추가되어 `target_modules` 기본값을 설정합니다.
    *   `get_peft_model` 함수가 `ADMM_LORA` 타입을 처리하도록 업데이트되었습니다.
    *   기존 `peft_config.peftype == "DORA"` 오타(`peftype` -> `peft_type`)가 수정되었습니다.

*   **`peft/src/peft/__init__.py` (수정)**
    *   `AdmmLoraConfig`와 `AdmmLoraModel` 클래스가 외부에서 직접 임포트될 수 있도록 노출되었습니다.

### 2.3. ADMM 학습 스크립트 (`DoRA/commonsense_reasoning/`)

*   **`admm_trainer.py` (새로 생성)**
    *   **`ADMMTrainer`**: `transformers.Trainer`를 상속하며, `compute_loss` 메소드를 오버라이드하여 ADMM 페널티를 손실에 통합합니다.
    *   **`ADMMCallback`**: `TrainerCallback`을 상속하며, `on_epoch_end` 이벤트에서 `ADMMManager.update_structure`를 주기적으로 호출하여 프루닝 마스크를 업데이트합니다.

*   **`finetune_admm.py` (새로 생성)**
    *   `finetune.py`를 기반으로 ADMM-LoRA 학습을 위한 메인 스크립트입니다.
    *   ADMM 관련 하이퍼파라미터(예: `pruning_epochs`, `target_param_ratio`, `saliency_criterion`)를 인자로 받습니다.
    *   `AdmmLoraConfig`를 사용하여 `get_peft_model`을 호출하고, `ADMMManager`를 초기화합니다.
    *   두 단계 학습(프루닝 단계, 물리적 슬라이싱, 미세 조정 단계)을 `ADMMTrainer`와 `Trainer`를 사용하여 오케스트레이션합니다.

### 2.4. SLURM 실행 스크립트 (`DoRA/commonsense_reasoning/`)

*   **`slurm_llama2_7B_ADMM.sh` (새로 생성)**
    *   `finetune_admm.py` 스크립트를 실행하기 위한 SLURM 배치 스크립트입니다.
    *   `lora_r`, `lora_alpha`, `output_dir`, `target_param_ratio` 등의 주요 파라미터를 인자로 받아 `finetune_admm.py`에 전달합니다.

## 3. 실행 방법

ADMM-LoRA 파인튜닝을 시작하려면, 다음 예시와 같이 `slurm_llama2_7B_ADMM.sh` 스크립트를 `sbatch` 명령어로 실행합니다.

```bash
# 예시: 초기 랭크 32, alpha 64, 목표 파라미터 비율 0.5로 실행
sbatch DoRA/commonsense_reasoning/slurm_llama2_7B_ADMM.sh 32 64 ./admm_results/r32_target0.5 0.5
```

이 명령어를 통해 `finetune_admm.py`가 실행되며, `output_dir`에 결과가 저장되고 `wandb`에도 로그가 기록됩니다.
