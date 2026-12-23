# Grading image: only Python, NumPy and SciPy. Build: docker build -t dml-grade utils/custom_gpt
FROM python:3.12-slim
RUN pip install --no-cache-dir numpy==1.26.4 scipy==1.13.1 && useradd -m grader
USER grader
