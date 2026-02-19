# MLOps Exam Pipeline

## Steps
1. Train model using Docker
2. Push model to Hugging Face
3. Evaluate using separate container

## Run Training
docker build -t hf-train .
docker run hf-train
