import os
import re
from transformers import T5Tokenizer, T5ForConditionalGeneration, TrainingArguments, Trainer
from datasets import Dataset

# 텍스트 파일 경로 설정
data_folder = 'Latex/txt'  # 실제 텍스트 데이터가 위치한 경로로 변경

# 텍스트 파일을 로드하는 함수
def load_txt_files(folder_path):
    """
    주어진 폴더에서 모든 텍스트 파일을 읽어들이고 데이터를 리스트로 반환
    """
    data = []
    for file_name in os.listdir(folder_path):
        if file_name.endswith('.txt'):  # 텍스트 파일만 처리
            file_path = os.path.join(folder_path, file_name)
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()  # 텍스트 파일 로드
                data.append(content)  # 데이터를 리스트에 추가
    return data

# 텍스트 파일에서 문제와 풀이를 추출하는 함수
def extract_problem_and_solution_txt(txt_data):
    """
    텍스트 데이터에서 '문제'와 '풀이' 항목을 추출하여 입력과 출력 데이터로 분리
    """
    input_data = []
    output_data = []
    
    for entry in txt_data:
        problems = re.findall(r'문제 \d+: (.*?)\n풀이: (.*?)\n', entry, re.DOTALL)
        for problem, solution in problems:
            input_data.append(problem.strip())
            output_data.append(solution.strip())
    
    return input_data, output_data

# 데이터 준비 함수
def prepare_dataset(data_folder):
    txt_entries = load_txt_files(folder_path=data_folder)
    input_data, output_data = extract_problem_and_solution_txt(txt_entries)
    
    if not input_data or not output_data:
        print("입력 데이터 또는 출력 데이터가 비어 있습니다.")
    
    # 데이터셋 생성
    dataset = Dataset.from_dict({
        'input_text': input_data,
        'target_text': output_data
    })
    
    return dataset

# 데이터 전처리 함수
def preprocess_data(examples, tokenizer, max_length=256):
    """
    입력 텍스트와 타겟 텍스트를 토큰화하여 모델이 학습할 수 있는 형식으로 변환
    """
    # 입력과 타겟 텍스트를 토큰화
    model_inputs = tokenizer(examples['input_text'], max_length=max_length, truncation=True, padding='max_length')
    labels = tokenizer(examples['target_text'], max_length=max_length, truncation=True, padding='max_length')

    # 타겟 텍스트의 토큰 ID를 라벨로 추가
    model_inputs['labels'] = labels['input_ids']
    return model_inputs

# 메인 실행 코드
if __name__ == "__main__":
    # 데이터셋 준비
    print("데이터셋 준비 중...")
    dataset = prepare_dataset(data_folder)
    
    # 데이터셋 분할 (학습/검증 데이터)
    print("데이터셋 분할 중...")
    split_dataset = dataset.train_test_split(test_size=0.2)  # 80% 학습, 20% 검증
    train_dataset = split_dataset["train"]
    valid_dataset = split_dataset["test"]
    
    # 모델과 토크나이저 로드
    print("모델과 토크나이저 로드 중...")
    model_name = "t5-large"  # T5-large 모델 이름으로 변경
    tokenizer = T5Tokenizer.from_pretrained(model_name)  # 토크나이저 로드
    model = T5ForConditionalGeneration.from_pretrained(model_name)  # 사전 학습된 모델 로드
    
    # 데이터 전처리
    print("데이터 전처리 중...")
    train_dataset = train_dataset.map(
        lambda examples: preprocess_data(examples, tokenizer),
        batched=True,
        remove_columns=["input_text", "target_text"]  # 원본 텍스트 제거
    )
    valid_dataset = valid_dataset.map(
        lambda examples: preprocess_data(examples, tokenizer),
        batched=True,
        remove_columns=["input_text", "target_text"]
    )
    
    # 훈련 인자 설정
    print("훈련 인자 설정 중...")
    training_args = TrainingArguments(
        output_dir="./results",           # 결과 저장 폴더
        eval_strategy="epoch",           # 매 에폭마다 평가
        logging_strategy="epoch",        # 매 에폭마다 로그 출력
        learning_rate=3e-5,              # 학습률 (조정 가능)
        per_device_train_batch_size=16,    # 학습 배치 크기
        per_device_eval_batch_size=16,     # 평가 배치 크기
        num_train_epochs=10,             # 학습 에폭 수
        weight_decay=0.01,               # 가중치 감소
        save_total_limit=2,               # 체크포인트 최대 개수
        save_strategy="epoch",            # 매 에폭마다 저장
        logging_dir="./logs",             # 로그 저장 경로
        logging_steps=100,                # 로그 출력 간격
        report_to="none",                 # 상태 보고 출력 비활성화
        remove_unused_columns=True,       # 사용하지 않는 열 제거
        fp16=True,                        # 혼합 정밀도 활성화
        gradient_accumulation_steps=4,    # 그래디언트 누적 단계
        gradient_checkpointing=True       # 그래디언트 체크포인팅 활성화
    )
    
    # Trainer 객체 생성 전에 train_dataset이 비어 있지 않은지 확인
    if len(train_dataset) == 0:
        raise ValueError("train_dataset이 비어 있습니다. 데이터셋을 확인하세요.")
    
    # Trainer 객체 생성
    print("Trainer 객체 생성 중...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        tokenizer=tokenizer
    )
    
    # 모델 학습
    print("모델 학습 시작...")
    trainer.train()
    
    # 학습된 모델 저장
    print("학습된 모델 저장 중...")
    model.save_pretrained("model/fine_tuned_model")  # 모델 저장
    tokenizer.save_pretrained("model/fine_tuned_model")  # 토크나이저 저장
    
    print("모델 학습 및 저장이 완료되었습니다.")