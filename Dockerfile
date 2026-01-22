FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/model.pkl .
COPY app ./app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

#docker build -t seoul-bike-api .

#docker run -p 8000:8000 seoul-bike-api

#http://localhost:8000/docs

#docker images

#docker tag seoul-bike-api harinisn09/seoul-bike-api:latest

#docker push harinisn09/seoul-bike-api:latest

#docker pull harinisn09/seoul-bike-api:latest

#docker run -p 8000:8000 harinisn09/seoul-bike-api:latest



