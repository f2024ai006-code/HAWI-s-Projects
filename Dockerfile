FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GRADIO_SERVER_NAME=0.0.0.0 GRADIO_ANALYTICS_ENABLED=False HOME=/home/appuser
WORKDIR /src
RUN useradd -m -u 1000 appuser
COPY app/requirements.txt requirements.txt
RUN pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY --chown=appuser:appuser app/ ./app/
USER appuser
RUN python app/get_models.py
EXPOSE 7860
CMD ["python","app/app.py"]

