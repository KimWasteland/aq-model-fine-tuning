# AQ Model: 문맥과 정답으로 질문을 생성하는 모델 파인튜닝

문맥(Context)과 정답(Answer)이 주어지면 그 정답을 이끌어 내는 질문(Question)을 생성하는 모델을 만드는 프로젝트입니다.
SQuAD 데이터셋으로 크기와 구조가 다른 네 가지 소형 언어 모델을 파인튜닝하고, BERTScore로 성능을 비교했습니다.
가장 성능이 좋았던 T5 large 모델을 Llama 3.2 3B Instruct와 연결해 개념이나 문맥만 입력하면 질문까지 자동으로 만들어 주는 파이프라인도 구성했습니다.

## 실험한 모델

| 구분 | 모델 | 파라미터 수 | 체크포인트 |
|:--|:--|:--|:--|
| 디코더 (Causal LM) | SmolLM2 | 135M | `HuggingFaceTB/SmolLM2-135M` |
| 디코더 (Causal LM) | SmolLM2 | 360M | `HuggingFaceTB/SmolLM2-360M` |
| 인코더 디코더 (Seq2Seq) | T5 base | 220M | `google-t5/t5-base` |
| 인코더 디코더 (Seq2Seq) | T5 large | 770M | `google-t5/t5-large` |
| 비교 기준 (파인튜닝 없음) | Llama 3.2 Instruct | 3B | `meta-llama/Llama-3.2-3B-Instruct` |

## 데이터와 입력 형식

SQuAD 학습 데이터 중 1만 개를 학습에 사용했습니다.

디코더 모델은 문맥, 정답, 질문을 한 줄로 이어 붙여 학습했습니다.

```
### Context: {context} ### Answer: {answer} ### Question: {question}
```

T5 모델은 문맥과 정답을 입력으로, 질문을 출력(label)으로 학습했습니다.

```
입력: ### Context: {context} ### Answer:{answer}
출력: {question}
```

## 학습 설정

| 항목 | 값 |
|:--|:--|
| 에폭 | 3 |
| 학습률 | 0.00005 |
| 배치 크기 | 135M과 T5 base는 16, 360M과 T5 large는 8 |
| 최대 길이 | 디코더 1024 토큰, T5 입력 512 토큰, 출력 64 토큰 |
| 양자화 | 4비트 NF4 (bitsandbytes) |
| LoRA | r 64, alpha 16, dropout 0.1 |
| 트레이너 | 디코더는 TRL `SFTTrainer`, T5는 `Seq2SeqTrainer` |
| 로그 | TensorBoard |

## 평가 결과

SQuAD 검증 데이터의 앞 3,200개에서 32개 간격으로 100개를 뽑아, 모델이 생성한 질문과 실제 질문을 BERTScore로 비교했습니다.

| 모델 | F1 | Precision | Recall |
|:--|:--:|:--:|:--:|
| **T5 large (770M)** | **0.9272** | **0.9280** | **0.9267** |
| T5 base (220M) | 0.9200 | 0.9203 | 0.9201 |
| Llama 3.2 3B Instruct (파인튜닝 없음) | 0.8999 | 0.9114 | 0.8890 |
| SmolLM2 360M (beam 5) | 0.8635 | 0.8719 | 0.8555 |
| SmolLM2 360M (beam 2) | 0.8614 | 0.8694 | 0.8538 |
| SmolLM2 135M | 0.8444 | 0.8591 | 0.8312 |

파인튜닝한 T5 모델은 두 크기 모두 파인튜닝하지 않은 Llama 3.2 3B보다 높은 점수를 받았습니다.
같은 규모에서는 인코더 디코더 구조인 T5가 디코더 구조인 SmolLM2보다 질문 생성에 더 적합했습니다.

## 자동 질문 생성 파이프라인

T5 large를 Llama 3.2 3B Instruct와 연결해 두 가지 파이프라인을 만들었습니다.

**1. 개념 입력 방식** (`AQMODEL_pipeline_A_Q_auto_context`)

개념(정답)을 입력하면 Llama가 그 개념을 설명하는 문맥을 만들고, T5가 문맥과 정답으로 질문을 생성합니다.

```
입력 개념: phonology
생성된 맥락: Phonology is the study of sound patterns in languages. ...
생성된 질문: What is the study of sound patterns in languages?
```

**2. 문맥 입력 방식** (`AQMODEL_pipeline_A_Q_auto_answer`)

문맥을 입력하면 Llama가 핵심 키워드 하나를 정답으로 뽑고, T5가 질문을 생성합니다.

```
입력 맥락: Plato (428 to 348 BCE) was a Greek philosopher and student of Socrates. He founded the Academy in Athens, ...
생성된 개념: Academy
생성된 질문: What was the name of the first institution of higher learning founded by Plato?
```

## 파일 구성

| 파일 | 내용 |
|:--|:--|
| `AQMODEL_SmolLM2_135M_학습코드 (1).ipynb` | SmolLM2 135M 학습 |
| `AQMODEL_SmolLM2_360M_학습코드 (1).ipynb` | SmolLM2 360M 학습 |
| `AQMODEL_T5_220M_학습코드 (1).ipynb` | T5 base 학습 |
| `AQMODEL_T5_770M_학습코드 (1).ipynb` | T5 large 학습 |
| `AQMODEL_평가코드 (1).ipynb` | 모든 모델의 BERTScore 평가 |
| `AQMODEL_pipeline_A_Q_auto_context (1).ipynb` | 개념 입력 파이프라인 |
| `AQMODEL_pipeline_A_Q_auto_answer (1) (1).ipynb` | 문맥 입력 파이프라인 |

## 실행 방법

모든 노트북은 Google Colab GPU 환경에서 실행하도록 작성되었습니다.

1. 노트북을 Colab에서 열고 GPU 런타임을 선택합니다.
2. `huggingface_hub.login('huggingface ID')` 부분에 본인의 Hugging Face 토큰을 넣습니다. Llama 3.2는 Hugging Face에서 사용 승인을 받아야 내려받을 수 있습니다.
3. 학습된 모델은 Google Drive에 저장되므로, 노트북 안의 저장 경로(`./drive/MyDrive/ColabNotebooks/...`)를 본인 환경에 맞게 바꿉니다.
4. 학습 노트북을 먼저 실행한 뒤, 평가 노트북과 파이프라인 노트북을 실행합니다.

주요 라이브러리는 `transformers`, `datasets`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `bert_score`입니다.
