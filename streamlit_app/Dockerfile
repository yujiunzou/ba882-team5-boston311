FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PORT=8080
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home app
COPY app.py .
COPY services/ services/
COPY views/ views/
COPY .streamlit/config.toml .streamlit/config.toml
USER app
EXPOSE 8080
CMD ["sh", "-c", "exec python -m streamlit run app.py --server.headless=true --server.address=0.0.0.0 --server.port=${PORT}"]
