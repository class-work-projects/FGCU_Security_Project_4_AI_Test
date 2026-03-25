FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY peer_node.py .

# PEER_ID and PORT can be overridden at runtime via -e / docker-compose env
ENV PEER_ID=peer-default
ENV PORT=5000

EXPOSE 5000

CMD ["python", "peer_node.py"]
