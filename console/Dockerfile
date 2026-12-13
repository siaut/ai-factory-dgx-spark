FROM python:3.12-slim
RUN pip install --no-cache-dir fastapi==0.118.* "uvicorn[standard]==0.37.*" requests kubernetes==34.* "huggingface_hub[hf_xet]>=0.35" pydantic "boto3>=1.35"
WORKDIR /app
COPY app.py s3_tls_proxy.py /app/
COPY static /app/static
EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--log-level", "warning"]
